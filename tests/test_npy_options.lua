--
-- .npy save/load compatibility options.
--

local numlua = require("numlua")

local path = TMPDIR .. "/npy-options.npy"

test("save accepts allow_pickle=false", function()
  local values = numlua.array({ 1, 2 }, { dtype = "int64" })
  assert_true(numlua.save(path, values, { allow_pickle = false }))
  assert_tensor(numlua.load(path), { 1, 2 })
  assert_error(function()
    numlua.save(path, values, { allow_pickle = true })
  end, "pickled")
end)

test("save accepts fix_imports", function()
  local values = numlua.array({ 3, 4 }, { dtype = "int64" })
  assert_true(numlua.save(path, values, { fix_imports = false }))
  assert_error(function()
    numlua.save(path, values, { fix_imports = 1 })
  end, "fix_imports")
end)

test("load rejects allow_pickle=true", function()
  local values = numlua.array({ 5, 6 }, { dtype = "int64" })
  numlua.save(path, values)
  assert_tensor(numlua.load(path, { allow_pickle = false }), { 5, 6 })
  assert_error(function() numlua.load(path, { allow_pickle = true }) end,
    "pickled")
end)

test("load rejects mmap_mode", function()
  local values = numlua.array({ 7, 8 }, { dtype = "int64" })
  numlua.save(path, values)
  assert_error(function() numlua.load(path, { mmap_mode = "r" }) end,
    "mmap_mode")
end)

test("load enforces max_header_size", function()
  local values = numlua.array({ 9, 10 }, { dtype = "int64" })
  numlua.save(path, values)
  assert_error(function() numlua.load(path, { max_header_size = 10 }) end,
    "max_header_size")
  assert_tensor(numlua.load(path, { max_header_size = 1000 }), { 9, 10 })
  assert_error(function() numlua.load(path, { nope = true }) end,
    "unknown option")
end)
