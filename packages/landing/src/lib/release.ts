/**
 * Canonical public installation facts.
 *
 * OBrian is not on PyPI yet. Every page, docs snippet and generated agent
 * prompt must install from the GitHub release assets below — do not add a
 * bare `uv tool install obrian` or `pip install obrian` instruction.
 *
 * `RELEASE_VERSION` tracks packages/python/pyproject.toml; the release tests
 * fail if the two drift apart.
 */
export const GITHUB = 'https://github.com/hieudoanm/obrian';
export const RELEASE_VERSION = '0.0.1';
export const RELEASE_LATEST = `${GITHUB}/releases/latest`;
export const RELEASE_DOWNLOAD_BASE = `${GITHUB}/releases/download`;
export const LATEST_TAG = 'latest';
export const TARBALL_NAME = 'obrian.tar.gz';
export const TARBALL_URL = `${RELEASE_DOWNLOAD_BASE}/${LATEST_TAG}/${TARBALL_NAME}`;
export const WHEEL_NAME = `obrian-${RELEASE_VERSION}-py3-none-any.whl`;
export const SDIST_NAME = `obrian-${RELEASE_VERSION}.tar.gz`;
export const WHEEL_URL = `${RELEASE_DOWNLOAD_BASE}/v${RELEASE_VERSION}/${WHEEL_NAME}`;
export const SDIST_URL = `${RELEASE_DOWNLOAD_BASE}/v${RELEASE_VERSION}/${SDIST_NAME}`;

export const RECOMMENDED_EXTRAS = '[hf,models,braindecode]';

/** The one recommended copy-paste install command. */
export const INSTALL_COMMAND = `uv tool install 'obrian${RECOMMENDED_EXTRAS} @ ${TARBALL_URL}'`;

export const PYPI_NOTICE =
  'OBrian is not published on PyPI yet — install from the GitHub release assets.';
