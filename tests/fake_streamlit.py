"""A minimal fake of the `streamlit` module that records every call, so app.py can be executed without a browser.
It checks that the app's code paths run and what text it shows. It cannot check real Streamlit behaviour or layout."""
import io

class StopApp(Exception): pass
class RerunApp(Exception): pass

class Ctx:
    def __init__(self, st): self._st = st
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, name): return getattr(self._st, name)

class FakeUpload(io.BytesIO):
    def __init__(self, name, data): super().__init__(data); self.name = name; self.size = len(data)

class FakeSt:
    def __init__(self, upload=None, pressed=()):
        self.calls, self.session_state, self.upload, self.pressed = [], {}, upload, set(pressed)
        self.sidebar = Ctx(self)
    def __getattr__(self, name):
        def f(*a, **k): self.calls.append((name, a, k))
        return f
    def columns(self, n): self.calls.append(("columns", (n,), {})); return [Ctx(self) for _ in range(n if isinstance(n, int) else len(n))]
    def tabs(self, names): self.calls.append(("tabs", (names,), {})); return [Ctx(self) for _ in names]
    def spinner(self, *a, **k): return Ctx(self)
    def expander(self, *a, **k): self.calls.append(("expander", a, k)); return Ctx(self)
    def file_uploader(self, *a, **k): self.calls.append(("file_uploader", a, k)); return self.upload
    def button(self, label, *a, **k): self.calls.append(("button", (label,), k)); return label in self.pressed
    def stop(self): raise StopApp()
    def rerun(self): raise RerunApp()
    def cache_resource(self, *a, **k):
        if a and callable(a[0]): return a[0]
        return lambda fn: fn
    # helpers for the tests
    def names(self): return [c[0] for c in self.calls]
    def texts(self):
        out = []
        for _, a, k in self.calls:
            for v in list(a) + list(k.values()):
                if isinstance(v, str): out.append(v)
        return out
    def of(self, name): return [(a, k) for n, a, k in self.calls if n == name]
