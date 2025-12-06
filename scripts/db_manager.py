"""
Database Management Script
Interactive tool to view and manage database tables.
"""
import asyncio
import sys
from pathlib import Path
from typing import List, Optional

# Add parent directory to path to import app modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import inspect as sqlalchemy_inspect
from tabulate import tabulate

from app.database import async_session_maker, engine
from app.models.user import User
from app.models.chat import Chat, Message
from app.models.playlist import Playlist, PlaylistSong
from app.models.refresh_token import RefreshToken


# Table mapping with descriptions
TABLES = {
    "users": {
        "model": User,
        "description": "User accounts and authentication data",
    },
    "chats": {
        "model": Chat,
        "description": "Chat sessions",
    },
    "messages": {
        "model": Message,
        "description": "Messages within chat sessions",
    },
    "playlists": {
        "model": Playlist,
        "description": "Generated playlists",
    },
    "playlist_songs": {
        "model": PlaylistSong,
        "description": "Songs within playlists",
    },
    "refresh_tokens": {
        "model": RefreshToken,
        "description": "JWT refresh tokens",
    },
}


class DatabaseManager:
    """Interactive database management tool."""
    
    def __init__(self):
        self.session: Optional[AsyncSession] = None
    
    async def __aenter__(self):
        self.session = async_session_maker()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def list_tables(self) -> None:
        """List all tables in the database with their structure."""
        print("\n" + "="*80)
        print("DATABASE TABLES AND STRUCTURE")
        print("="*80 + "\n")
        
        async with engine.connect() as conn:
            for table_name, table_info in TABLES.items():
                print(f"\n📋 Table: {table_name}")
                print(f"   Description: {table_info['description']}")
                
                # Get row count
                result = await conn.execute(
                    text(f"SELECT COUNT(*) FROM {table_name}")
                )
                count = result.scalar()
                print(f"   Row count: {count}")
                
                # Get columns using information_schema
                columns_query = text("""
                    SELECT column_name, data_type, is_nullable, column_default
                    FROM information_schema.columns
                    WHERE table_name = :table_name
                    ORDER BY ordinal_position
                """)
                result = await conn.execute(columns_query, {"table_name": table_name})
                columns = result.fetchall()
                
                print(f"   Columns:")
                
                for col in columns:
                    col_name, col_type, nullable, default = col
                    nullable_str = "NULL" if nullable == "YES" else "NOT NULL"
                    print(f"      • {col_name:<30} {col_type:<20} {nullable_str}")
                
                print("-" * 80)
    
    async def view_table_data(self, table_name: str, limit: int = 50) -> None:
        """View data entries in a specific table."""
        if table_name not in TABLES:
            print(f"\n❌ Table '{table_name}' not found!")
            return
        
        model = TABLES[table_name]["model"]
        
        try:
            from sqlalchemy import select
            stmt = select(model).limit(limit)
            result = await self.session.execute(stmt)
            rows = result.scalars().all()
            
            if not rows:
                print(f"\n📭 No data found in table '{table_name}'")
                return
            
            print(f"\n" + "="*80)
            print(f"DATA FROM TABLE: {table_name} (showing up to {limit} rows)")
            print("="*80 + "\n")
            
            # Convert rows to dictionaries
            data = []
            for row in rows:
                row_dict = {}
                for column in sqlalchemy_inspect(row).mapper.column_attrs:
                    value = getattr(row, column.key)
                    # Format the value for display
                    if value is None:
                        row_dict[column.key] = "NULL"
                    elif isinstance(value, str) and len(value) > 50:
                        row_dict[column.key] = value[:47] + "..."
                    else:
                        row_dict[column.key] = str(value)
                data.append(row_dict)
            
            # Display as table
            if data:
                headers = list(data[0].keys())
                rows_list = [[row[h] for h in headers] for row in data]
                print(tabulate(rows_list, headers=headers, tablefmt="grid"))
                print(f"\nTotal rows shown: {len(data)}")
            
        except Exception as e:
            print(f"\n❌ Error fetching data: {str(e)}")
    
    async def clear_table(self, table_name: str) -> None:
        """Clear all data from a specific table."""
        if table_name not in TABLES:
            print(f"\n❌ Table '{table_name}' not found!")
            return
        
        # Confirmation
        print(f"\n⚠️  WARNING: This will delete ALL data from table '{table_name}'")
        confirm = input("Type 'DELETE' to confirm: ").strip()
        
        if confirm != "DELETE":
            print("❌ Deletion cancelled")
            return
        
        try:
            model = TABLES[table_name]["model"]
            from sqlalchemy import delete
            
            stmt = delete(model)
            result = await self.session.execute(stmt)
            await self.session.commit()
            
            print(f"\n✅ Successfully cleared table '{table_name}'")
            print(f"   Rows deleted: {result.rowcount}")
            
        except Exception as e:
            await self.session.rollback()
            print(f"\n❌ Error clearing table: {str(e)}")

    async def clear_all_tables(self) -> None:
        """Clear all data from every table (ordered to respect FK constraints)."""
        print("\n⚠️  WARNING: This will delete ALL DATA from all tables.")
        confirm = input("Type 'DELETE ALL' to confirm: ").strip()

        if confirm != "DELETE ALL":
            print("❌ Deletion cancelled")
            return

        # Deletion order to avoid foreign key violations
        deletion_order = [
            "playlist_songs",
            "messages",
            "playlists",
            "chats",
            "refresh_tokens",
            "users",
        ]

        try:
            from sqlalchemy import delete
            total_deleted = 0

            for table_name in deletion_order:
                model = TABLES[table_name]["model"]
                result = await self.session.execute(delete(model))
                total_deleted += result.rowcount or 0

            await self.session.commit()
            print("\n✅ Successfully cleared all tables")
            print(f"   Total rows deleted: {total_deleted}")
        except Exception as e:
            await self.session.rollback()
            print(f"\n❌ Error clearing all tables: {str(e)}")
    
    async def get_table_statistics(self) -> None:
        """Show statistics for all tables."""
        print("\n" + "="*80)
        print("DATABASE STATISTICS")
        print("="*80 + "\n")
        
        async with engine.connect() as conn:
            stats_data = []
            
            for table_name, table_info in TABLES.items():
                result = await conn.execute(
                    text(f"SELECT COUNT(*) FROM {table_name}")
                )
                count = result.scalar()
                stats_data.append([
                    table_name,
                    table_info['description'],
                    count
                ])
            
            print(tabulate(
                stats_data,
                headers=["Table", "Description", "Row Count"],
                tablefmt="grid"
            ))
    
    async def view_table_details(self, table_name: str) -> None:
        """View detailed information about a specific table."""
        if table_name not in TABLES:
            print(f"\n❌ Table '{table_name}' not found!")
            return
        
        print(f"\n" + "="*80)
        print(f"DETAILED INFORMATION: {table_name}")
        print("="*80 + "\n")
        
        table_info = TABLES[table_name]
        print(f"Description: {table_info['description']}")
        print(f"Model File: app/models/{table_name.rstrip('s')}.py")
        
        async with engine.connect() as conn:
            # Row count
            result = await conn.execute(
                text(f"SELECT COUNT(*) FROM {table_name}")
            )
            count = result.scalar()
            print(f"Total Rows: {count}\n")
            
            # Columns
            columns_query = text("""
                SELECT column_name, data_type, is_nullable, column_default
                FROM information_schema.columns
                WHERE table_name = :table_name
                ORDER BY ordinal_position
            """)
            result = await conn.execute(columns_query, {"table_name": table_name})
            columns = result.fetchall()
            
            print("Columns:")
            column_data = []
            for col in columns:
                col_name, col_type, nullable, default = col
                default_str = default if default else '-'
                column_data.append([
                    col_name,
                    col_type,
                    nullable,
                    default_str
                ])
            
            print(tabulate(
                column_data,
                headers=["Column", "Type", "Nullable", "Default"],
                tablefmt="grid"
            ))
            
            # Foreign keys
            fk_query = text("""
                SELECT
                    kcu.column_name,
                    ccu.table_name AS foreign_table_name,
                    ccu.column_name AS foreign_column_name
                FROM information_schema.table_constraints AS tc
                JOIN information_schema.key_column_usage AS kcu
                    ON tc.constraint_name = kcu.constraint_name
                    AND tc.table_schema = kcu.table_schema
                JOIN information_schema.constraint_column_usage AS ccu
                    ON ccu.constraint_name = tc.constraint_name
                    AND ccu.table_schema = tc.table_schema
                WHERE tc.constraint_type = 'FOREIGN KEY'
                    AND tc.table_name = :table_name
            """)
            result = await conn.execute(fk_query, {"table_name": table_name})
            foreign_keys = result.fetchall()
            
            if foreign_keys:
                print("\nForeign Keys:")
                fk_data = []
                for fk in foreign_keys:
                    col_name, ref_table, ref_col = fk
                    fk_data.append([col_name, ref_table, ref_col])
                print(tabulate(
                    fk_data,
                    headers=["Column", "References Table", "References Column"],
                    tablefmt="grid"
                ))
            
            # Indexes
            idx_query = text("""
                SELECT
                    i.relname AS index_name,
                    a.attname AS column_name,
                    ix.indisunique AS is_unique
                FROM pg_class t
                JOIN pg_index ix ON t.oid = ix.indrelid
                JOIN pg_class i ON i.oid = ix.indexrelid
                JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = ANY(ix.indkey)
                WHERE t.relname = :table_name
                    AND t.relkind = 'r'
                ORDER BY i.relname, a.attnum
            """)
            result = await conn.execute(idx_query, {"table_name": table_name})
            indexes = result.fetchall()
            
            if indexes:
                print("\nIndexes:")
                # Group by index name
                idx_dict = {}
                for idx in indexes:
                    idx_name, col_name, is_unique = idx
                    if idx_name not in idx_dict:
                        idx_dict[idx_name] = {"columns": [], "unique": is_unique}
                    idx_dict[idx_name]["columns"].append(col_name)
                
                idx_data = []
                for idx_name, idx_info in idx_dict.items():
                    idx_data.append([
                        idx_name,
                        ', '.join(idx_info["columns"]),
                        'YES' if idx_info["unique"] else 'NO'
                    ])
                print(tabulate(
                    idx_data,
                    headers=["Index Name", "Columns", "Unique"],
                    tablefmt="grid"
                ))


async def main_menu():
    """Main interactive menu."""
    print("\n" + "="*80)
    print("DATABASE MANAGEMENT TOOL - MelodyMind Backend")
    print("="*80)
    
    async with DatabaseManager() as db_manager:
        while True:
            print("\n" + "-"*80)
            print("MAIN MENU")
            print("-"*80)
            print("1. List all tables and their structure")
            print("2. View statistics for all tables")
            print("3. View detailed information about a specific table")
            print("4. View data entries in a table")
            print("5. Clear a table (delete all data)")
            print("6. Clear ALL tables (delete everything)")
            print("7. Exit")
            print("-"*80)
            
            choice = input("\nEnter your choice (1-6): ").strip()
            
            if choice == "1":
                await db_manager.list_tables()
            
            elif choice == "2":
                await db_manager.get_table_statistics()
            
            elif choice == "3":
                print("\nAvailable tables:")
                for i, table_name in enumerate(TABLES.keys(), 1):
                    print(f"{i}. {table_name}")
                table_choice = input("\nEnter table name: ").strip()
                await db_manager.view_table_details(table_choice)
            
            elif choice == "4":
                print("\nAvailable tables:")
                for i, table_name in enumerate(TABLES.keys(), 1):
                    print(f"{i}. {table_name}")
                table_choice = input("\nEnter table name: ").strip()
                limit = input("Enter number of rows to display (default 50): ").strip()
                limit = int(limit) if limit.isdigit() else 50
                await db_manager.view_table_data(table_choice, limit)
            
            elif choice == "5":
                print("\nAvailable tables:")
                for i, table_name in enumerate(TABLES.keys(), 1):
                    print(f"{i}. {table_name}")
                table_choice = input("\nEnter table name to clear: ").strip()
                await db_manager.clear_table(table_choice)
            
            elif choice == "6":
                await db_manager.clear_all_tables()
            
            elif choice == "7":
                print("\n👋 Goodbye!")
                break
            
            else:
                print("\n❌ Invalid choice. Please try again.")


if __name__ == "__main__":
    try:
        asyncio.run(main_menu())
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Fatal error: {str(e)}")
        import traceback
        traceback.print_exc()
