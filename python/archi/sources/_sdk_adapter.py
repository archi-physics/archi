"""Bridge this distribution's readers to the substrate's adapter contract.

The readers return ``ConnectorRun``, the public SDK's run result, which
deliberately omits the substrate-only fields (raw cursor, applied token,
bootstrap identity). A source registry names a class, and the substrate runs
that class through its ``SourceAdapter`` contract, reading exactly those
fields — so a reader cannot be registered directly. Since the connector
migration (#641) that combination raised
``AttributeError: 'ConnectorRun' object has no attribute 'next_cursor'`` on
every run.

``okg.deployment.ConnectorAdapter`` is the framework's supported bridge: it
drives a connector and returns what the runner expects. Readers keep the
``run(run_id, mode=...)`` signature they have, so this module wraps them in
the connector shape the adapter drives. The packs' source templates
(``bundles/packs/*/sources/``) name the adapter classes, so an installed instance runs the same reader code
through the supported contract.
"""

from __future__ import annotations

import inspect
import sys
from types import ModuleType
from typing import Any

from okg.deployment import ConnectorAdapter


def emit_targets(reader: type, *shared: ModuleType) -> list[type | ModuleType]:
    """Fingerprint the reader, its module-level fact builders and shared helpers.

    Keep shared modules explicit so a change to an unrelated connector
    does not cause this reader to reprocess an unchanged cache.
    """
    return [reader, sys.modules[reader.__module__], *shared]


class _ReaderConnector:
    """Call a reader that takes ``(run_id, mode=...)`` from a run context."""

    def __init__(self, reader: Any) -> None:
        self._reader = reader
        self.name = reader.name
        self.profile = reader.profile

    def run(self, ctx: Any) -> Any:
        if ctx.sync_scope:
            # These readers replay their whole selected input; a narrowed
            # scope would silently return the full walk and claim it was
            # the narrowed one.
            raise ValueError(
                f"{self.name} does not support narrowed sync scopes",
            )
        return self._reader.run(ctx.run_id, mode=ctx.mode)


class ReaderAdapter(ConnectorAdapter):
    """Construct one reader from its registry parameters and drive it.

    Subclasses set ``reader_class`` and declare the reader's ``profile`` and
    ``change_probe_kind`` as class-level string LITERALS: the substrate reads
    ``change_probe_kind`` by parsing the module's AST (it imports nothing) and
    ``profile`` with ``inspect.getattr_static``, both before it constructs
    anything. A reference such as ``profile = Reader.profile`` parses as an
    ``ast.Attribute`` and reads as absent.

    The adapter deliberately forwards nothing but ``preflight`` and the
    change probe. ``cache_paths`` is NOT forwarded: it is this distribution's
    own reader detail (the readers that have it pass it to their preflight and
    content hash), the substrate never reads it, and two of the wrapped
    readers -- ``TwikiCrawlSource`` and ``TwikiEOSSource`` -- do not define it
    at all, so forwarding it raised ``AttributeError`` for anything that
    touched it.
    """

    reader_class: Any = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Publish the wrapped reader's real signature on the subclass.

        ``__init__`` below takes ``**params`` only, and the substrate refuses
        that under strict admission: ``source_param_unconsumed`` --
        "**kwargs is not proof of consumption" (okg
        ``substrate/ingest/adapter_factory.py``, which reads the constructor
        with ``inspect.signature`` and requires a NAMED keyword parameter for
        every authored param). The shipped templates are still on the legacy admission path,
        so the refusal is dormant, but the same ``**kwargs`` also means a
        misspelled registry parameter is no longer caught when the adapter is
        bound -- it travels as far as the reader.

        ``inspect.signature`` honours ``__signature__``, so declaring the
        reader's own signature here makes both work. The claim cannot drift:
        ``__init__`` forwards ``params`` to ``reader_class`` untouched, so the
        reader's signature IS the adapter's accepted parameter set.
        """
        super().__init_subclass__(**kwargs)
        reader = cls.__dict__.get("reader_class")
        if reader is not None:
            cls.__signature__ = inspect.signature(reader)

    def __init__(self, **params: Any) -> None:
        # Bind before constructing so an unexpected parameter is reported
        # against the declared signature, naming the adapter the registry
        # names rather than the reader it happens to wrap.
        inspect.signature(type(self)).bind(**params)
        reader = type(self).reader_class(**params)
        super().__init__(_ReaderConnector(reader))
        #: The wrapped reader. Preflight and change probes stay the reader's
        #: own behavior; this class adds no source semantics.
        self.reader = reader
        self.change_probe = reader.change_probe

    def preflight(self, *args: Any, **kwargs: Any) -> Any:
        return self.reader.preflight(*args, **kwargs)
