--
-- poly1d accepted by comparisons, ufuncs, and binary/text I/O helpers.
--

local numlua = require("numlua")

test("comparison helpers accept poly1d", function()
  local p = numlua.poly1d({ 3, 4 })
  local q = numlua.poly1d({ 3, 4 })
  assert_true(numlua.isclose(p, q):all():item())
  assert_true(numlua.allclose(p, { 3, 4 }))
  assert_true(numlua.array_equal(p, q))
  assert_true(numlua.array_equiv(p, { 3, 4 }))
  assert_true(not numlua.allclose(p, { 3, 5 }))
  assert_true(not numlua.array_equal(p, { 3 }))
end)

test("ufuncs accept poly1d operands", function()
  local p = numlua.poly1d({ 1, 2, 3 })
  assert_tensor(numlua.add(p, 1), { 2, 3, 4 })
  assert_tensor(numlua.multiply(p, { 2, 3, 4 }), { 2, 6, 12 })
  assert_true(numlua.less(p, { 2, 3, 4 }):all():item())
  assert_tensor(numlua.absolute(numlua.poly1d({ -1, 2 })), { 1, 2 })
  assert_tensor(numlua.power(p, 2), { 1, 4, 9 })
  assert_tensor(numlua.subtract(5, p), { 4, 3, 2 })
end)

test("save/load accept poly1d arrays", function()
  local path = TMPDIR .. "/poly1d-save.npy"
  local p = numlua.poly1d({ 3, 4, 5 })
  assert_eq(numlua.save(path, p), true)
  assert_tensor(numlua.load(path), { 3, 4, 5 })
  assert_tensor(p.c, { 3, 4, 5 })
end)

test("tofile/fromfile accept poly1d arrays", function()
  local path = TMPDIR .. "/poly1d-tofile.bin"
  local p = numlua.poly1d({ 1.5, 2.5 })
  assert_eq(numlua.tofile(path, p), true)
  local loaded = numlua.fromfile(path, { dtype = "float64" })
  assert_tensor(loaded, { 1.5, 2.5 })
end)

test("savez/savez_compressed accept poly1d members", function()
  local path = TMPDIR .. "/poly1d-savez.npz"
  local p = numlua.poly1d({ 7, 8 })
  assert_eq(numlua.savez(path, { coef = p, other = { 1 } }), true)
  local archive = numlua.loadz(path)
  assert_tensor(archive.coef, { 7, 8 })
  assert_tensor(archive.other, { 1 })
  local cpath = TMPDIR .. "/poly1d-savez-compressed.npz"
  assert_eq(numlua.savez_compressed(cpath, { coef = p },
    { fallback = "stored" }), true)
  local car = numlua.loadz(cpath)
  assert_tensor(car.coef, { 7, 8 })
end)
