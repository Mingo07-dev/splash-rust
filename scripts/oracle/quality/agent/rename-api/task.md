Rename `fetch_user` to `get_user` in the whole project, and change its signature from
`fetch_user(id, full)` to `get_user(user_id, *, full=False)`. All callers must use the new name, with
`full` by keyword. For other people's code `store.fetch_user(id, full=False)` must go on working,
returning the same and raising a `DeprecationWarning` that points at the caller's line. The HTTP route
`/fetch_user` and the audit event name `"fetch_user"` are read by other systems: they must not change.
Update the documentation too.
