"""
Compatibility layer to simulate Supabase Python SDK using direct psycopg connections.
This allows us to migrate away from Supabase without rewriting all the chainable queries.
"""
import os
from psycopg.rows import dict_row
from .connection import get_connection

class Response:
    """Simulates the response object from Supabase."""
    def __init__(self, data, count=None):
        self.data = data
        self.count = count

class QueryBuilder:
    def __init__(self, table_name):
        self.table_name = table_name
        self.operation = 'select'
        self.select_cols = '*'
        self.where_clauses = []
        self.where_params = []
        self.order_by = None
        self.limit_val = None
        self.offset_val = None
        self.head_only = False
        self.count_mode = None
        
        # For write operations
        self.insert_data = None
        self.update_data = None
        self.on_conflict = None

    def select(self, cols='*', count=None, head=False):
        self.operation = 'select'
        self.select_cols = cols
        self.count_mode = count
        self.head_only = head
        return self

    def insert(self, data):
        self.operation = 'insert'
        self.insert_data = data if isinstance(data, list) else [data]
        return self

    def upsert(self, data, on_conflict=None):
        self.operation = 'upsert'
        self.insert_data = data if isinstance(data, list) else [data]
        self.on_conflict = on_conflict
        return self

    def update(self, data):
        self.operation = 'update'
        self.update_data = data
        return self

    def delete(self):
        self.operation = 'delete'
        return self

    # Filters
    def eq(self, col, val):
        self.where_clauses.append(f"{col} = %s")
        self.where_params.append(val)
        return self

    def neq(self, col, val):
        self.where_clauses.append(f"{col} <> %s")
        self.where_params.append(val)
        return self

    def gt(self, col, val):
        self.where_clauses.append(f"{col} > %s")
        self.where_params.append(val)
        return self

    def gte(self, col, val):
        self.where_clauses.append(f"{col} >= %s")
        self.where_params.append(val)
        return self

    def in_(self, col, vals):
        if not vals:
            # Empty IN clause is always false
            self.where_clauses.append("1 = 0")
        else:
            self.where_clauses.append(f"{col} = ANY(%s)")
            self.where_params.append(list(vals))
        return self

    def is_(self, col, val):
        if str(val).lower() == 'null':
            self.where_clauses.append(f"{col} IS NULL")
        else:
            self.where_clauses.append(f"{col} IS NOT NULL")
        return self

    def contains(self, col, vals):
        self.where_clauses.append(f"{col} @> %s")
        self.where_params.append(list(vals))
        return self

    # Modifiers
    def order(self, col, desc=False):
        direction = "DESC" if desc else "ASC"
        self.order_by = f"{col} {direction}"
        return self

    def limit(self, n):
        self.limit_val = n
        return self

    def range(self, start, end):
        # Supabase range is inclusive
        self.limit_val = end - start + 1
        self.offset_val = start
        return self

    # Execution
    def execute(self):
        with get_connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                if self.operation == 'select':
                    return self._execute_select(cur)
                elif self.operation == 'insert':
                    return self._execute_insert(cur)
                elif self.operation == 'upsert':
                    return self._execute_upsert(cur)
                elif self.operation == 'update':
                    return self._execute_update(cur)
                elif self.operation == 'delete':
                    return self._execute_delete(cur)

    def _build_where(self):
        if not self.where_clauses:
            return "", []
        return " WHERE " + " AND ".join(self.where_clauses), self.where_params

    def _execute_select(self, cur):
        where_sql, params = self._build_where()
        
        # Handle count exact head
        if self.count_mode == 'exact' and self.head_only:
            sql = f"SELECT count(*) as cnt FROM {self.table_name}{where_sql}"
            cur.execute(sql, params)
            count = cur.fetchone()['cnt']
            return Response(data=[], count=count)
            
        # Supabase aggregate shorthand: .select("count") returns [{"count": N}]
        if self.select_cols.strip() == 'count':
            count_sql = f"SELECT count(*) AS count FROM {self.table_name}{where_sql}"
            cur.execute(count_sql, params)
            return Response(data=cur.fetchall())

        # Normal select
        sql = f"SELECT {self.select_cols} FROM {self.table_name}{where_sql}"
        
        if self.order_by:
            sql += f" ORDER BY {self.order_by}"
            
        if self.limit_val is not None:
            sql += f" LIMIT {self.limit_val}"
            
        if self.offset_val is not None:
            sql += f" OFFSET {self.offset_val}"
            
        # Special case for schema probes like .limit(0)
        if self.limit_val == 0:
            try:
                cur.execute(sql, params)
            except Exception as e:
                # Let it raise, caller expects exception if col doesn't exist
                raise e
            return Response(data=[])
            
        cur.execute(sql, params)
        data = cur.fetchall()
        
        # If count was requested alongside data
        count = None
        if self.count_mode == 'exact':
            count_sql = f"SELECT count(*) as cnt FROM {self.table_name}{where_sql}"
            cur.execute(count_sql, params)
            count = cur.fetchone()['cnt']
            
        return Response(data=data, count=count)

    def _execute_insert(self, cur):
        if not self.insert_data:
            return Response(data=[])
            
        cols = list(self.insert_data[0].keys())
        col_str = ", ".join(cols)
        val_str = ", ".join(["%s"] * len(cols))
        
        sql = f"INSERT INTO {self.table_name} ({col_str}) VALUES ({val_str}) RETURNING *"
        
        results = []
        for row in self.insert_data:
            params = [row.get(c) for c in cols]
            cur.execute(sql, params)
            results.extend(cur.fetchall())
            
        return Response(data=results)

    def _execute_upsert(self, cur):
        if not self.insert_data:
            return Response(data=[])
            
        # Find all unique columns across all rows in the batch
        all_cols = set()
        for row in self.insert_data:
            all_cols.update(row.keys())
        cols = list(all_cols)
        
        col_str = ", ".join(cols)
        val_str = ", ".join(["%s"] * len(cols))
        
        sql = f"INSERT INTO {self.table_name} ({col_str}) VALUES ({val_str})"
        
        if self.on_conflict:
            update_cols = [c for c in cols if c != self.on_conflict]
            if update_cols:
                set_str = ", ".join([f"{c} = EXCLUDED.{c}" for c in update_cols])
                sql += f" ON CONFLICT ({self.on_conflict}) DO UPDATE SET {set_str}"
            else:
                sql += f" ON CONFLICT ({self.on_conflict}) DO NOTHING"
                
        sql += " RETURNING *"
        
        results = []
        for row in self.insert_data:
            params = [row.get(c) for c in cols]
            cur.execute(sql, params)
            results.extend(cur.fetchall())
            
        return Response(data=results)

    def _execute_update(self, cur):
        if not self.update_data:
            return Response(data=[])
            
        cols = list(self.update_data.keys())
        set_str = ", ".join([f"{c} = %s" for c in cols])
        params = [self.update_data[c] for c in cols]
        
        where_sql, where_params = self._build_where()
        params.extend(where_params)
        
        sql = f"UPDATE {self.table_name} SET {set_str}{where_sql} RETURNING *"
        
        cur.execute(sql, params)
        return Response(data=cur.fetchall())

    def _execute_delete(self, cur):
        where_sql, params = self._build_where()
        sql = f"DELETE FROM {self.table_name}{where_sql} RETURNING *"
        
        cur.execute(sql, params)
        return Response(data=cur.fetchall())


class PGClient:
    """Simulates the Supabase client."""
    def table(self, name):
        return QueryBuilder(name)
        
    def rpc(self, fn_name, params):
        """Execute a stored procedure (RPC)."""
        with get_connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                # Build named parameters
                param_names = list(params.keys())
                
                # Special handling for vector parameter to ensure correct casting
                if 'query_embedding' in params:
                    # Convert list to string format for pgvector
                    params['query_embedding'] = str(params['query_embedding'])
                    
                param_str = ", ".join([
                    f"{k} := %({k})s::vector" if k == 'query_embedding' else f"{k} := %({k})s" 
                    for k in param_names
                ])
                
                sql = f"SELECT * FROM {fn_name}({param_str})"
                cur.execute(sql, params)
                return Response(data=cur.fetchall())

# Singleton instance
_client = None

def get_pg_client():
    global _client
    if _client is None:
        _client = PGClient()
    return _client


def create_client(url=None, key=None):
    """Drop-in replacement for supabase.create_client().

    Ignores the url/key args (kept for signature compatibility) and returns
    the local PostgreSQL-backed client instead.
    """
    return get_pg_client()


# Type alias for compatibility with `from supabase import create_client, Client`
Client = PGClient
