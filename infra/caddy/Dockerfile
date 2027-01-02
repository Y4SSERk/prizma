# syntax=docker/dockerfile:1.7
# The React build, served by Caddy with the caddy-ratelimit module (not in the official image).
# Build from the repo root: docker build -f infra/caddy/Dockerfile .
FROM node:24-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM caddy:2.10-builder AS builder
# The port-binding capability goes: a pod without privileges may not run a file that carries one.
RUN xcaddy build --with github.com/mholt/caddy-ratelimit && setcap -r /usr/bin/caddy

FROM caddy:2.10-alpine
COPY --from=builder /usr/bin/caddy /usr/bin/caddy
COPY infra/caddy/Caddyfile /etc/caddy/Caddyfile
COPY --from=web /web/dist /srv
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
    CMD wget -q -O /dev/null http://127.0.0.1:2019/config/ || exit 1
