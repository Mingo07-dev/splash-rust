`client.py` reads all the pages of an API through a `transport`. In production it loses items, asks the
same page for ever and gives up on errors that would pass. `API.md` describes the API: make the client
follow it. Keep the names and parameters of `Client` and `ApiError`.
