"""Parameters shared by local scripts and Databricks notebooks."""

import os


def parameters(namespace: dict, defaults: dict) -> dict:
    dbutils = namespace.get("dbutils")
    result = {}
    for key, default in defaults.items():
        if dbutils is None:
            result[key] = os.environ.get(f"S2A_{key.upper()}", str(default))
        else:
            try:
                result[key] = dbutils.widgets.get(key)
            except Exception:
                dbutils.widgets.text(key, str(default))
                result[key] = str(default)
    return result


def finish(namespace: dict, result: dict) -> None:
    import json
    serialized = json.dumps(result, indent=2, default=str)
    print(serialized)
    if namespace.get("dbutils") is not None:
        namespace["dbutils"].notebook.exit(serialized)
