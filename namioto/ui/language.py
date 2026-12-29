# SPDX-License-Identifier: AGPL-3.0-only
"""Qt's translation plumbing for `namioto.i18n`'s catalogs.

`CatalogTranslator` is a `QTranslator` backed by `i18n.CATALOGS` instead of a `.qm` file, so widgets
can translate with the ordinary Qt `self.tr(...)` / `QCoreApplication.translate(...)` API. Installing
or replacing it makes Qt deliver `QEvent.LanguageChange` to the live widgets; windows that override
`changeEvent` for it re-run `tr` in their `retranslateUi` method, which is Qt's standard pattern for
switching language without a restart.
"""

from __future__ import annotations

from PySide6.QtCore import QTranslator
from PySide6.QtWidgets import QApplication

from namioto import i18n

CATALOG_CONTEXT = "namioto"
_translator: CatalogTranslator | None = None


class CatalogTranslator(QTranslator):
    """Serves the catalog of `i18n.current()` to Qt's `tr` / `translate` calls.

    Returns `None` (Qt's null `QString`) for a string the catalog does not hold, which is QTranslator's
    way of saying "not translated": Qt then falls back to the source text, as `i18n.tr` does.
    """

    def translate(
        self,
        context: str,
        sourceText: str,
        disambiguation: str | None = None,
        n: int = -1,
    ) -> str | None:
        return i18n.CATALOGS.get(i18n.current(), {}).get(sourceText)

    def isEmpty(self) -> bool:
        # QTranslator's base implementation is empty until a .qm file is loaded; ours never is
        return False


def install_catalog_translator(app: QApplication | None = None) -> CatalogTranslator | None:
    """Put the catalog translator last in Qt's chain (so it wins) and emit `LanguageChange`."""
    app = app or QApplication.instance()
    if not isinstance(app, QApplication):
        return None
    global _translator
    if _translator is None:
        _translator = CatalogTranslator(app)
    # re-installing after Qt's own translators keeps the catalog first in reverse lookup order
    app.removeTranslator(_translator)
    app.installTranslator(_translator)
    return _translator


def switch_language(code: str) -> bool:
    """Switch `i18n` and Qt's translators to `code`; live windows retranslate on `LanguageChange`."""
    target = i18n.resolve(code)
    if target == i18n.current():
        return False
    i18n.set_language(target)
    from namioto.ui.app import _install_translations

    _install_translations(i18n.current())  # Qt's own buttons and file dialogs
    install_catalog_translator()  # our strings; also notifies every open widget
    return True
