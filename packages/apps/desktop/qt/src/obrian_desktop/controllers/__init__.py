"""QObject controllers backing the QML UI.

Each controller exposes page data as ``QVariantList``/``QVariantMap``
properties with NOTIFY signals, plus ``Q_INVOKABLE`` actions. Heavy work
still goes through ``DesktopContext.tasks`` — controllers only marshal
results back to the GUI thread via Qt signals.
"""
