# syntax=docker/dockerfile:1

FROM rust:1.100-bookworm AS build

# Download the map datasets, extraction will occur in-container to reduce image size
WORKDIR /maps

RUN wget https://storage.googleapis.com/super-metroid-map-rando/maps/v113-tame.tgz
RUN tar xfz v113-tame.tgz --directory /maps && rm v113-tame.tgz
RUN wget https://storage.googleapis.com/super-metroid-map-rando/maps/v110c-wild.tgz
RUN tar xfz v110c-wild.tgz --directory /maps && rm v110c-wild.tgz

# Now copy over the source code and build the real binary
COPY rust /rust
WORKDIR /rust
RUN --mount=type=cache,id=maprando-cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=maprando-cargo-git,target=/usr/local/cargo/git \
    --mount=type=cache,id=maprando-rust-1100-target,target=/rust/target \
    cargo build --locked --release --bin maprando-web && \
    cp /rust/target/release/maprando-web /maprando-web

# Now restart with a slim base image and just copy over the binary and data needed at runtime.
FROM debian:bookworm-slim
COPY maps/vanilla /maps/vanilla
COPY patches /patches
COPY gfx /gfx
COPY sm-json-data /sm-json-data
COPY MapRandoSprites /MapRandoSprites
COPY TitleScreen /TitleScreen
COPY room_geometry.json /
COPY palette_smart_exports /palette_smart_exports
COPY visualizer /visualizer
# Both stages will run in parallel until the build stage is refernced,
# at which point this stage will wait for the `build` stage to complete, so delay these until last
COPY --from=build /maps /maps
COPY --from=build /rust/data /rust/data
COPY --from=build /rust/static /rust/static
# Since the bin is the most likely thing to have changed, copy it last to avoid invalidating the rest of the steps
COPY --from=build /maprando-web /rust/maprando-web
WORKDIR /rust
ENTRYPOINT ["/rust/maprando-web"]
