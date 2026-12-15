"""Load a Colab session pickle (tests/p5_cache) on a machine without pyarrow: Arrow string columns become python strings."""
import pickle, numpy as np, pandas as pd

def _restore_array(state):
    typ, length, null_count, offset, buffers, children, dictionary = state[:7]
    valid, offs, data = buffers[0], buffers[1], buffers[2]
    o = np.frombuffer(bytes(offs), dtype=np.int64 if typ == "large_string" else np.int32)[offset:offset + length + 1]
    raw = bytes(data) if data is not None else b""
    vals = [raw[o[i]:o[i + 1]].decode() for i in range(length)]
    if valid is not None and null_count:
        bits = np.unpackbits(np.frombuffer(bytes(valid), np.uint8), bitorder="little")[offset:offset + length]
        vals = [v if b else None for v, b in zip(vals, bits)]
    return np.array(vals, dtype=object)

class _ASA(pd.arrays.StringArray):
    def __setstate__(self, st):
        if not isinstance(st, dict):
            return pd._libs.arrays.NDArrayBacked.__setstate__(self, st)
        arr = st["_pa_array"]
        na = st.get("_dtype").na_value if hasattr(st.get("_dtype"), "na_value") else np.nan
        vals = np.array([na if v is None else v for v in arr], dtype=object)
        pd._libs.arrays.NDArrayBacked.__setstate__(self, (vals, pd.StringDtype("python", na_value=na)))

def _sdtype(*a, **k):
    na = k.get("na_value", a[1] if len(a) > 1 else pd.NA)
    return pd.StringDtype("python", na_value=na)

class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == "pyarrow.lib":
            return {"_restore_array": _restore_array, "type_for_alias": lambda s: s,
                    "py_buffer": lambda b: b, "chunked_array": lambda arrs, type=None: np.concatenate(arrs) if arrs else np.array([], object)}.get(name, lambda *a, **k: None)
        if mod == "pandas.arrays" and name == "ArrowStringArray":
            return _ASA
        if name == "StringDtype":
            return _sdtype
        return super().find_class(mod, name)

def load(path):
    with open(path, "rb") as fh:
        return U(fh).load()
