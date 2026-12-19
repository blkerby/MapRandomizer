# Super Metroid Map Rando

This repository is a clone of the map rando project, version 113, which randomly rearranges how the Super Metroid rooms connect to each other, creating fresh randomized worlds for players to explore. You can play a 113 seed at [Classic Map Rando](https://classicmaprando.com).

## Classic Map Rando

Classic Map Rando is an independent preservation project.

**Your game. Your version. Your challenge.**

Our goal is preservation, accessibility, and player choice,
while respecting the original creators and contributors.

- Original project: https://github.com/blkerby/MapRandomizer
- Latest original release: https://maprando.com
- Classic website: https://classicmaprando.com
- Community Discord: https://discord.gg/kawyGMq9Yv

## Development

### Requirements

- Git
- Docker Engine with BuildKit
- Docker Compose v2
- Internet access during the initial build
- A legally obtained, compatible Super Metroid ROM

The Docker build uses Rust 1.100 and Debian Bookworm.

### Windows users

Enable Git symlinks before cloning:

    git config --global core.symlinks true

Windows Developer Mode may also be required.

### Clone the repository

    git clone --recurse-submodules https://github.com/a-hdez/MapRando-v113.git
    cd MapRando-v113

For an existing checkout:

    git submodule update --init --recursive

### Build and run

On Linux, prepare the runtime directories:

    mkdir -p my-seeds analytics
    chmod 700 my-seeds analytics

Create the local configuration:

    printf 'HOST_UID=%s\nHOST_GID=%s\nHOST_PORT=8080\n' "$(id -u)" "$(id -g)" > .env

Build and start the application:

    docker compose up --build -d

Depending on your Docker installation, sudo may be required.

Open http://localhost:8080 in your browser.

### Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| HOST_UID | 1000 | Container user ID |
| HOST_GID | 1000 | Container group ID |
| HOST_PORT | 8080 | Local HTTP port |

The default configuration binds only to localhost.

The supplied Compose configuration includes a read-only
container filesystem, dropped Linux capabilities, resource
limits, bounded logs, and writable runtime mounts.

These are baseline protections, not a complete public
hosting security architecture.

### Runtime data

- my-seeds/: Generated seed data
- analytics/: Private SQLite usage database

Both directories must be writable by the container user.
Runtime data must not be committed or publicly served.
Back up these directories separately when needed.

### Service management

    docker compose ps
    docker compose logs --tail 100
    docker compose stop
    docker compose start
    docker compose down

Rebuild after source changes:

    docker compose up --build -d

### Application options

- --seed-repository-url file:my-seeds
- --seed-repository-url mem
- --debug
- --static-visualizer
- --parallelism
- --dev
- --help

The Docker image defines the application entrypoint.
Do not repeat the executable name in container arguments.

In-memory seed storage is lost when the process exits.
Google Cloud Storage support has been removed.

### Native Cargo development

Docker Compose is the recommended and tested deployment method.

Install the Rust toolchain and download the original map pools:

    cd maps
    wget https://storage.googleapis.com/super-metroid-map-rando/maps/v113-tame.tgz
    tar xfz v113-tame.tgz && rm v113-tame.tgz
    wget https://storage.googleapis.com/super-metroid-map-rando/maps/v110c-wild.tgz
    tar xfz v110c-wild.tgz && rm v110c-wild.tgz
    cd ..

Run the web service:

    cd rust
    cargo run --locked --bin maprando-web -- --seed-repository-url mem

The analytics implementation uses the absolute database path
/rust/analytics/stats.sqlite3. Native deployments must provide
that writable location or adapt the analytics configuration.

The original development CLI can be invoked from rust/:

    cargo run --locked --bin maprando-cli -- --map ../maps/v110c-wild/10000.json --input-rom YOUR-PATH-TO-VANILLA-ROM --output-rom OUTPUT-ROM-FILENAME

Native Cargo operation and the development CLI have not
been independently verified for this contribution.

## Privacy

The application uses a randomly generated browser identifier
stored locally in the browser to measure visits and successful
seed generation.

The analytics database records browser identifiers, timestamps,
and successful seed identifiers. It has no IP address fields.
Request headers and peer addresses are no longer collected
in generated seed metadata.

Browser identifiers are not verified identities or unique people.

Hosting providers and reverse proxies may independently
process or retain network information.

## License and attribution

The original MIT license and copyright notices are retained.
Separate submodules and third-party assets may have their
own licensing requirements.

See CHANGELOG-CLASSIC.md for contribution details and
validation limitations.
