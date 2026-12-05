--
-- .npz save/load compatibility options.
--

local numlua = require("numlua")

local path = TMPDIR .. "/npz-options.npz"

test("savez accepts allow_pickle=false", function()
  assert_true(numlua.savez(path, {
    a = numlua.array({ 1, 2 }, { dtype = "int64" }),
  }, { allow_pickle = false }))
  assert_tensor(numlua.loadz(path).a, { 1, 2 })
  assert_error(function()
    numlua.savez(path, { a = numlua.zeros(1) }, { allow_pickle = true })
  end, "pickled")
end)

test("savez accepts fix_imports", function()
  assert_true(numlua.savez(path, {
    a = numlua.array({ 3 }, { dtype = "int64" }),
  }, { fix_imports = true }))
  assert_error(function()
    numlua.savez(path, { a = numlua.zeros(1) }, { fix_imports = 1 })
  end, "fix_imports")
end)

test("loadz rejects allow_pickle=true", function()
  numlua.savez(path, { a = numlua.array({ 4 }, { dtype = "int64" }) })
  assert_tensor(numlua.loadz(path, { allow_pickle = false }).a, { 4 })
  assert_error(function()
    numlua.loadz(path, { allow_pickle = true })
  end, "pickled")
end)

test("loadz rejects mmap_mode", function()
  numlua.savez(path, { a = numlua.array({ 5 }, { dtype = "int64" }) })
  assert_error(function()
    numlua.loadz(path, { mmap_mode = "r" })
  end, "mmap_mode")
end)

test("loadz forwards max_header_size and load auto-detects", function()
  numlua.savez(path, { a = numlua.array({ 6 }, { dtype = "int64" }) })
  assert_error(function()
    numlua.loadz(path, { max_header_size = 10 })
  end, "max_header_size")
  assert_tensor(numlua.loadz(path, { max_header_size = 1000 }).a, { 6 })
  assert_tensor(numlua.load(path, { max_header_size = 1000 }).a, { 6 })
  assert_error(function()
    numlua.load(path, { nope = true })
  end, "unknown option")
end)
