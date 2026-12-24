--
-- lib.npyio.DataSource local path helpers.
--

local numlua = require("numlua")

test("DataSource constructor and abspath", function()
  local source = numlua.lib.npyio.DataSource(TMPDIR)
  assert_eq(source.root, TMPDIR)
  assert_eq(source:abspath("array.npy"), TMPDIR .. "/array.npy")
  assert_eq(source:abspath("/tmp/abs.npy"), "/tmp/abs.npy")
  local root = numlua.lib.npyio.DataSource("/")
  assert_eq(root:abspath("tmp/x"), "/tmp/x")
  assert_error(function() numlua.lib.npyio.DataSource("") end,
    "non-empty root")
  assert_error(function() source:abspath("") end, "non-empty path")
end)

test("DataSource exists checks relative files", function()
  local source = numlua.lib.npyio.DataSource(TMPDIR)
  local path = TMPDIR .. "/datasource-exists.txt"
  local handle = assert(io.open(path, "w"))
  handle:write("x")
  handle:close()
  assert_eq(source:exists("datasource-exists.txt"), true)
  assert_eq(source:exists("missing.txt"), false)
  assert_error(function() source:exists("") end, "non-empty path")
end)

test("DataSource open tracks and close closes handles", function()
  local source = numlua.lib.npyio.DataSource(TMPDIR)
  local handle = source:open("datasource-open.txt", "w")
  assert_eq(io.type(handle), "file")
  handle:write("hello")
  source:close()
  assert_eq(io.type(handle), "closed file")
  local reopened = numlua.lib.npyio.DataSource(TMPDIR):open(
    "datasource-open.txt", "r")
  assert_eq(reopened:read("*a"), "hello")
  reopened:close()
end)

test("DataSource save and load helpers work on relative paths", function()
  local source = numlua.lib.npyio.DataSource(TMPDIR)
  local t = numlua.array({ 1, 2, 3 }, { dtype = "int32" })
  assert_eq(source:save("datasource.npy", t), true)
  assert_tensor(source:load("datasource.npy"), { 1, 2, 3 })
end)

test("DataSource validates closed state and open errors", function()
  local source = numlua.lib.npyio.DataSource(TMPDIR)
  assert_error(function()
    source:open("datasource-missing-dir/x.txt", "r")
  end, "cannot open")
  assert_error(function() source:open("x.txt", "") end, "mode")
  source:close()
  assert_error(function() source:open("x.txt", "r") end, "closed")
  assert_error(function() source:load("x.npy") end, "closed")
  assert_error(function() source:save("x.npy", { 1 }) end, "closed")
  assert_eq(source:close(), true)
end)
