# Classic Map Rando - v113 preservation contribution

## Purpose

Restore accessibility to historical Map Rando v113 using
a modernized application and deployment environment.

The intention is to preserve the original gameplay,
difficulty definitions, map pools, and randomization behavior.

## Build modernization

- Updated Rust and Debian container environments.
- Updated Actix web and multipart dependencies.
- Updated object storage and compression dependencies.
- Added a local crypto-hash compatibility implementation.
- Removed the legacy OpenSSL dependency.
- Added bundled SQLite support.
- Retained the original randomization engine and map pools.
- Added portable Docker Compose configuration.

## Security and privacy

- Added seed identifier and relative path validation.
- Added randomization and customization input validation.
- Added multipart request limits.
- Restricted static visualizer asset access.
- Improved storage and request error handling.
- Added cryptographically generated spoiler tokens.
- Removed request headers and peer addresses from seed metadata.
- Reduced sensitive application logging.
- Added baseline container security restrictions.
- Excluded runtime data from version control.

## Usage statistics

- Added private SQLite usage statistics.
- Added randomly generated browser identifiers.
- Added successful seed generation tracking.
- Analytics failures do not intentionally prevent generation.
- Browser identifiers are not verified individual users.

## Website and attribution

- Added Classic Map Rando preservation branding.
- Added preservation mission and privacy information.
- Retained original project attribution and links.
- Updated community Discord links.
- Updated the website address in the in-game credits.

## Sprite compatibility

- Added 46 additional sprites adapted for v113.
- Added 92 corresponding PNG and GIF previews.
- Updated the sprite manifest while retaining creator attribution.
- Included the Mega Man X (Bearded) compatibility fix.

Sprite assets are supplied as a separate Git patch for the
MapRandoSprites submodule. The main application patch contains
the corresponding website previews.

Permission to use the sprites has been confirmed by the
Classic Map Rando maintainer. Applicable third-party
redistribution terms should be respected.

Both patches are required to reproduce the expanded sprite
collection.

## Validation completed

- Docker Compose configuration validation passed.
- Application built successfully from the publishing checkout.
- Container startup and homepage retrieval passed.
- Test seed generation and storage passed.
- Successful seed generation recorded in SQLite.
- SQLite integrity check passed.
- Runtime data Git exclusions verified.
- Credits patch checksum matched the hosted version.
- Original license unchanged.
- Original submodule base revisions verified.
- Additional sprite assets and previews verified against the development source.

## Validation limitations

- The initial portable build used the original sprite collection.
- The build reused cached Docker layers.
- A completely cache-free build has not been demonstrated.
- Exhaustive gameplay and customization testing is incomplete.
- Race-mode unlocking requires further regression testing.
- Native Cargo web and CLI operation remain unverified.
- No independent security audit has been performed.

## Deployment scope

This contribution contains application source and generic
local deployment configuration.

Private hosting infrastructure, credentials, network
configuration, monitoring systems, generated seeds, ROMs,
analytics databases, and operational backups are excluded.

Original copyright and contributor attribution are retained.


## Final publishing validation

The complete publishing repository was built and tested using Docker.

- Application compilation and container startup succeeded.
- Seed generation and persistent seed storage succeeded.
- Analytics recording and SQLite integrity checks succeeded.
- Included 46 additional sprite source images, 46 static previews,
  46 animated previews, and 46 corresponding IPS patches.
- All 135 sprite IPS patches match the development installation.
- Mega Man X (Bearded) customization and ROM download succeeded.
- Original repository license remains unchanged.
- Development backups, logs, runtime databases, generated seeds,
  and private deployment configuration are excluded.
- Staged changes passed whitespace validation and a targeted
  private-information scan.

The initial publishing build omitted the additional sprite IPS
patches. These were subsequently included, verified, rebuilt,
and successfully tested.

Not every sprite has been individually gameplay-tested.
The final downloaded ROM was not independently hardware-tested
during this publishing validation.
