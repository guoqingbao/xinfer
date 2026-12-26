"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const test = require("node:test");
const { resolveArtifact } = require("../scripts/install");

const releases = "https://github.com/guoqingbao/xinfer/releases";
const sha = "a".repeat(64);
const manifest = [
  `${sha}  ./xinfer-1.2.3-linux-x64-sm80.tar.gz`,
  `${sha}  ./xinfer-1.2.3-linux-arm64-sm121.tar.gz`,
  `${sha} *xinfer-1.2.3-darwin-arm64-metal.tar.gz`,
  `${sha}  ./xinfer-linux-x64-sm80.deb`,
].join("\n");

function resolve(t, build, env = {}, sums = manifest) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "xinfer-test-"));
  t.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
  const fetchFile = t.mock.fn((url, dest) => fs.writeFileSync(dest, sums));
  return resolveArtifact(build, tmp, env, fetchFile).then((artifact) => ({
    ...artifact,
    manifestUrl: fetchFile.mock.calls[0].arguments[0],
  }));
}

test("latest manifest selects the matching build and fixes the archive URL to that release", async (t) => {
  for (const build of ["linux-x64-sm80", "linux-arm64-sm121", "darwin-arm64-metal"]) {
    const result = await resolve(t, build);
    assert.equal(result.manifestUrl, `${releases}/latest/download/SHA256SUMS`);
    assert.equal(result.url, `${releases}/download/v1.2.3/xinfer-1.2.3-${build}.tar.gz`);
    assert.equal(result.checksum, sha);
  }
});

test("version pins, custom tags and mirrors bypass latest", async (t) => {
  for (const [env, base] of [
    [{ XINFER_INSTALL_VERSION: "1.2.3" }, `${releases}/download/v1.2.3`],
    [{ XINFER_INSTALL_TAG: "custom" }, `${releases}/download/custom`],
    [{ XINFER_INSTALL_BASE_URL: "https://mirror.example" }, "https://mirror.example"],
  ]) {
    const result = await resolve(t, "linux-x64-sm80", env);
    assert.equal(result.manifestUrl, `${base}/SHA256SUMS`);
    assert.equal(result.url, `${base}/xinfer-1.2.3-linux-x64-sm80.tar.gz`);
  }
});

test("reject missing, malformed, ambiguous or unpinned matches", async (t) => {
  const build = "linux-x64-sm80";
  await assert.rejects(resolve(t, "linux-x64-sm90"), /found 0/);
  await assert.rejects(resolve(t, build, {}, manifest.replace(sha, "abc")), /found 0/);
  await assert.rejects(resolve(t, build, {}, manifest + "\n" + manifest), /found 2/);
  await assert.rejects(resolve(t, build, { XINFER_INSTALL_VERSION: "1.2.4" }), /found 0/);
});
