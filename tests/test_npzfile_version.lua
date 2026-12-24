--
-- lib.npyio.NpzFile and version metadata aliases.
--

local numlua = require("numlua")

test("NpzFile constructor exposes sorted files", function()
  local path = TMPDIR .. "/npzfile-test.npz"
  numlua.savez(path, { b = { 2, 3 }, a = { 1 } })
  local archive = numlua.lib.npyio.NpzFile(path)
  assert_near(archive.files, { "a", "b" })
end)

test("NpzFile member access and get fallback", function()
  local path = TMPDIR .. "/npzfile-access.npz"
  numlua.savez(path, { b = { 2, 3 }, a = { 1 } })
  local archive = numlua.lib.npyio.NpzFile(path)
  assert_tensor(archive.a, { 1 })
  assert_tensor(archive["b"], { 2, 3 })
  assert_eq(archive:get("missing"), nil)
  assert_eq(archive:get("missing", 42), 42)
  assert_error(function()
    return archive.unknown
  end, "not found")
end)

test("NpzFile keys/values/items expose archive members", function()
  local path = TMPDIR .. "/npzfile-views.npz"
  numlua.savez(path, { b = { 2, 3 }, a = { 1 } })
  local archive = numlua.lib.npyio.NpzFile(path)
  assert_near(archive:keys(), { "a", "b" })
  local values = archive:values()
  assert_tensor(values[1], { 1 })
  assert_tensor(values[2], { 2, 3 })
  local items = archive:items()
  assert_tensor(items.a, { 1 })
  assert_tensor(items.b, { 2, 3 })
  assert_error(function() archive:get(1) end, "string")
end)

test("NpzFile close blocks data access and is idempotent", function()
  local path = TMPDIR .. "/npzfile-close.npz"
  numlua.savez(path, { a = { 1, 2 } })
  local archive = numlua.lib.npyio.NpzFile(path)
  assert_eq(archive:is_closed(), false)
  assert_eq(archive:close(), true)
  assert_eq(archive:is_closed(), true)
  assert_eq(archive:close(), true)
  assert_error(function() return archive.a end, "closed")
  assert_error(function() return archive:get("a") end, "closed")
  assert_error(function() return archive:keys() end, "closed")
  assert_error(function() return archive:values() end, "closed")
  assert_error(function() return archive:items() end, "closed")
end)

test("version metadata aliases expose current facade version", function()
  assert_eq(numlua.__version__, numlua.VERSION)
  assert_eq(numlua.version.version, numlua.VERSION)
  assert_eq(numlua.version.full_version, numlua.VERSION)
  assert_eq(numlua.version.short_version, numlua.VERSION)
  assert_eq(numlua.version.release, true)
  assert_eq(type(numlua.version.git_revision), "string")
end)
