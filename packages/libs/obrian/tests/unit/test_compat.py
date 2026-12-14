"""Packaging surface: the ``obrian`` console script resolves to the CLI app."""


def test_console_script_resolves():
    from importlib.metadata import entry_points

    scripts = {
        entry.name: entry.value
        for entry in entry_points(group="console_scripts")
        if entry.name == "obrian"
    }

    assert scripts == {"obrian": "obrian.cli.main:app"}
