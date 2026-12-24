"""Monty guest scaffolding. No host resources are bound in the guest."""

# All code below runs inside the guest. Aliases retain the ready callback.
SETUP = """
import json
_pmm_locals = locals

# Monty currently materializes generator expressions. Pull a single element
# at a time so an unused iterator or a short circuit cannot dispatch a tool.
class _pmm_stream:
    def __init__(self, source, select, nested):
        self.source = iter(source)
        self.select = select
        self.nested = nested
        self.segment = iter(())
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.closed:
            raise StopIteration
        # Only a successfully returned element reopens the iterator.
        self.closed = True
        while True:
            try:
                item = next(self.segment)
            except StopIteration:
                outer = next(self.source)
                try:
                    selected = self.select(outer)
                except StopIteration:
                    raise RuntimeError("generator raised StopIteration")
                self.segment = selected[0] if self.nested and selected else iter(selected)
            else:
                self.closed = False
                return item

# Native reductions cannot suspend for callbacks. Keep the loop in guest
# Python and preserve an explicitly rebound function of the same name.
def _pmm_reduce(op, items, guarded):
    if op is any:
        for value in items:
            if value:
                return True
        return False
    if op is all:
        for value in items:
            if not value:
                return False
        return True
    if guarded:
        raise NotImplementedError("Use the built-in any or all for a nested generator")
    return op(items)

# Monty cannot subclass dict. Capture on each truthy assignment, even via aliases.
# update(...) deliberately follows dict.update, bypassing __setitem__.
_pmm_pending = [None]
class _AnswerDict:
    def __init__(self, value=None):
        self.data = {"content": "", "ready": False}
        if isinstance(value, dict):
            self.data.update(value)
    def __setitem__(self, key, value):
        self.data[key] = value
        if key == "ready" and value:
            _pmm_pending[0] = str(self.data.get("content", ""))
    def __getitem__(self, key):
        return self.data[key]
    def __len__(self):
        return len(self.data)
    def __iter__(self):
        return iter(self.data)
    def __repr__(self):
        return repr(self.data)
    def __contains__(self, key):
        return key in self.data
    def __eq__(self, other):
        return self.data == (other.data if isinstance(other, _AnswerDict) else other)
    def get(self, *a): return self.data.get(*a)
    def keys(self): return self.data.keys()
    def values(self): return self.data.values()
    def items(self): return self.data.items()
    def copy(self): return self.data.copy()
    def update(self, *a, **kw): return self.data.update(*a, **kw)
    def clear(self): return self.data.clear()
    def pop(self, *a): return self.data.pop(*a)
    def setdefault(self, *a): return self.data.setdefault(*a)

_pmm_saved = {"answer": _AnswerDict(), "json": json, "context_0": _pmm_context, "context": _pmm_context}
def SHOW_VARS():
    available = {}
    for k,v in _pmm_saved.items():
        if k != 'answer':
            available[k] = type(v).__name__
    return "Available variables: " + repr(available)

# Only successful turns publish new bindings. Shared list/dict mutations and
# pending answers survive an exception, just as in the research REPL.
def _pmm_commit(updates, order):
    # The host supplies the lexical bindings from the validated cell.
    # Never import extra keys from a guest-produced mapping.
    for k in order:
        if k in updates and k.isidentifier() and k not in _pmm_reserved and not k.startswith('_'):
            _pmm_saved[k] = updates[k]
    a = _pmm_saved['answer']
    if not isinstance(a, _AnswerDict):
        if isinstance(a, dict) and a.get('ready') and _pmm_pending[0] is None:
            _pmm_pending[0] = str(a.get('content',''))
        _pmm_saved['answer'] = _AnswerDict(a)
    _pmm_saved['context'] = _pmm_saved['context_0']
"""
METADATA = """
_pmm_final = _pmm_pending[0]
_pmm_pending[0] = None
_pmm_oversized = _pmm_final is not None and len(_pmm_final) > _pmm_output_chars
if _pmm_oversized:
    _pmm_final = None
(_pmm_final, _pmm_oversized, list(_pmm_saved), [k for k,v in _pmm_saved.items() if isinstance(v, (str,int,float,bool,list,dict,tuple,_AnswerDict))])
"""
