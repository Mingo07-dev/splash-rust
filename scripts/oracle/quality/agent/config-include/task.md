Extend `settings/loader.py`, whose `load(path)` reads a JSON settings file. Add, without breaking what
works today:

1. `"include"`: a path or a list of paths, relative to the file that names them. Included files are
   read first, in order; later ones win over earlier ones, and the file itself wins over all of them.
   Objects are merged key by key at every depth; anything else is replaced. The `include` key is not
   in the result.
2. A file that includes itself, directly or through others, raises `ConfigError` whose message holds
   the names of the files of the cycle. The same file included twice without a cycle is fine.
3. In every string value, at any depth, `${NAME}` is replaced by the environment variable, `${NAME:-x}`
   by `x` if it is unset or empty, and `$${` stands for a literal `${`. An unset `${NAME}` without a
   default raises `ConfigError` with the name in its message. This is done after merging, so a value
   that was replaced by a later file is never looked up.
4. A missing or malformed file raises `ConfigError` with its path in the message.
