# Database Manager Script

Interactive command-line tool for managing and viewing the MelodyMind database.

## Features

- 📋 **List All Tables**: View all database tables with their structure, columns, and row counts
- 📊 **Statistics Dashboard**: Quick overview of all tables and their data counts
- 🔍 **Detailed Table Information**: View comprehensive details including columns, foreign keys, indexes
- 👁️ **View Data**: Browse data entries in any table with customizable row limits
- 🗑️ **Clear Tables**: Safely delete all data from a specific table (with confirmation)

## Database Tables

The script manages these tables:

1. **users** - User accounts and authentication data
2. **chats** - Chat sessions
3. **messages** - Messages within chat sessions
4. **playlists** - Generated playlists
5. **playlist_songs** - Songs within playlists
6. **refresh_tokens** - JWT refresh tokens

## Installation

1. Ensure you have the required dependencies:
```bash
pip install tabulate
```

Or install from requirements.txt:
```bash
pip install -r requirements.txt
```

2. Make sure your `.env` file is configured with the correct `DATABASE_URL`

## Usage

Run the script from the project root directory:

```bash
python scripts/db_manager.py
```

### Menu Options

#### 1. List all tables and their structure
Shows all tables with:
- Table description
- Row count
- All columns with types and constraints

#### 2. View statistics for all tables
Quick summary table showing row counts for all tables

#### 3. View detailed information about a specific table
Comprehensive information including:
- Column details (name, type, nullable, default)
- Foreign key relationships
- Indexes

#### 4. View data entries in a table
Browse actual data from any table:
- Displays data in a formatted table
- Customize the number of rows to display
- Long text fields are truncated for readability

#### 5. Clear a table
Delete all data from a specific table:
- Requires typing "DELETE" to confirm
- Shows the number of rows deleted
- Safely rolls back on errors

#### 6. Exit
Close the application

## Safety Features

- ⚠️ **Confirmation Required**: Clearing tables requires explicit confirmation
- 🔄 **Transaction Rollback**: Errors are caught and rolled back automatically
- 🛡️ **Read-Only by Default**: Most operations are non-destructive
- 📝 **Clear Output**: All operations provide clear feedback

## Examples

### Viewing User Data
```
Enter your choice: 4
Enter table name: users
Enter number of rows to display (default 50): 10
```

### Clearing Test Data
```
Enter your choice: 5
Enter table name to clear: messages
Type 'DELETE' to confirm: DELETE
```

## Notes

- The script uses async SQLAlchemy sessions
- Data display is formatted using the `tabulate` library
- Long strings (>50 chars) are automatically truncated in table view
- All database operations respect foreign key constraints

## Troubleshooting

**"Table not found" error**: Make sure you type the exact table name (use option 1 to see all table names)

**Connection error**: Check your `.env` file has the correct `DATABASE_URL`

**Import error**: Ensure all dependencies are installed: `pip install -r requirements.txt`
