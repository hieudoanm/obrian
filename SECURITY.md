# Security policy

## Supported versions

The `master` branch is supported. Security fixes are applied to the default branch; there are no long-term support release lines.

## Reporting a vulnerability

Do not disclose security vulnerabilities in public GitHub issues.

Please report privately through GitHub's private security advisory workflow for
this repository when available, or contact the maintainer through the channels
listed on <https://github.com/hieudoanm>.

Include reproduction steps, affected versions or commits, platform details, and
any relevant logs with secrets and personal data removed.

## Security posture

This is a research project working with human neuroimaging data:

- **it is not a medical device** and produces no diagnostic or clinical output;
- human brain data is sensitive personal data — only de-identified, consented
  datasets may be used, and no subject-level data may be committed;
- dataset references must point at official distribution channels.

## Sensitive areas

Extra review is required for changes involving:

- data loading pipelines and dataset handling;
- any persistence of subject-level data;
- model weights provenance and supply chain;
- published results that could re-identify individuals.
