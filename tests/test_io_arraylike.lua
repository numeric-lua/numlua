--
-- Array-like inputs for save/tofile/savez/savetxt.
--

local numlua = require("numlua")

test("save accepts a table", function()
  local path = TMPDIR .. "/io-arraylike-save.npy"
  assert_true(numlua.save(path, { 1, 2 }))
  local loaded = numlua.load(path)
  assert_tensor(loaded, { 1, 2 })
  os.remove(path)
end)

test("tofile accepts a table", function()
  local path = TMPDIR .. "/io-arraylike-tofile.bin"
  assert_true(numlua.tofile(path, { 1, 2 }))
  local loaded = numlua.fromfile(path, { dtype = "float32", count = 2 })
  assert_tensor(loaded, { 1, 2 })
  os.remove(path)
end)

test("savez accepts table values", function()
  local path = TMPDIR .. "/io-arraylike-savez.npz"
  assert_true(numlua.savez(path, { x = { 1, 2 } }))
  local loaded = numlua.load(path)
  assert_tensor(loaded.x, { 1, 2 })
  os.remove(path)
end)

test("savez_compressed accepts table values", function()
  local path = TMPDIR .. "/io-arraylike-savez-compressed.npz"
  assert_true(numlua.savez_compressed(path, { x = { 1, 2 } },
    { fallback = "stored" }))
  local loaded = numlua.load(path)
  assert_tensor(loaded.x, { 1, 2 })
  os.remove(path)
end)

test("savetxt accepts a table", function()
  local path = TMPDIR .. "/io-arraylike-savetxt.txt"
  assert_true(numlua.savetxt(path, { 1, 2 }, { fmt = "%d" }))
  local loaded = numlua.loadtxt(path)
  assert_tensor(loaded, { 1, 2 })
  os.remove(path)
end)
