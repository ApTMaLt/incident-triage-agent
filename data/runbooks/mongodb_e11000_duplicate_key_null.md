# Title: MongoDB E11000 Duplicate Key Error on Null Field

## Symptoms
- `E11000 duplicate key error index dup key: { : null }`

## Root Cause
A unique index exists on an optional field; MongoDB indexes missing fields as `null`, so only one document without that field is allowed unless the index is `sparse` or `partial`.

## Remediation
1. Inspect existing indexes on the affected collection in `mongosh`:
   ```javascript
   db.<collection>.getIndexes()
   ```
2. Identify documents missing or having `null` for the indexed field.
3. Replace the plain unique index with a **partial unique index** (recommended over `sparse` for explicit type checks):
   ```javascript
   db.<collection>.createIndex({ <field>: 1 }, { unique: true, partialFilterExpression: { <field>: { $exists: true, $type: "string" } } })
   ```

## Source
- Reviewed from StackOverflow #24430220 (score: 377/349): https://stackoverflow.com/questions/24430220
