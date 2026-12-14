/**
 * Canonical public installation facts.
 *
 * OBrian is published on PyPI — every page, docs snippet and generated agent
 * prompt installs with a plain `uv tool install obrian[...]` / `pip install`
 * from PyPI. Do not point users at GitHub release asset URLs.
 *
 * `RELEASE_VERSION` tracks packages/libs/obrian/pyproject.toml; the release tests
 * fail if the two drift apart.
 */
export const GITHUB = 'https://github.com/hieudoanm/obrian';
export const PYPI = 'https://pypi.org/project/obrian';
export const RELEASE_VERSION = '0.0.1';
export const RELEASE_LATEST = `${GITHUB}/releases/latest`;

export const RECOMMENDED_EXTRAS = '[hf,models,braindecode]';

/** The one recommended copy-paste install command. */
export const INSTALL_COMMAND = `uv tool install 'obrian${RECOMMENDED_EXTRAS}'`;
export const PIP_COMMAND = `pip install 'obrian${RECOMMENDED_EXTRAS}'`;
