--
-- minmax, iterable, little_endian, and top-level matvec/vecmat aliases.
--

local numlua = require("numlua")

test("minmax returns minimum and maximum", function()
  local minimum, maximum = numlua.minmax({ 3, 1, 4, 2 })
  assert_near(minimum:item(), 1, 1e-9)
  assert_near(maximum:item(), 4, 1e-9)
  local row_min, row_max = numlua.minmax({ { 1, 5 }, { 4, 2 } }, 2)
  assert_tensor(row_min, { 1, 2 })
  assert_tensor(row_max, { 5, 4 })
  local keep_min, keep_max = numlua.minmax({ { 1, 5 }, { 4, 2 } }, 2, true)
  assert_shape(keep_min, { 2, 1 })
  assert_shape(keep_max, { 2, 1 })
end)

test("iterable recognizes tables/tensors/strings and rejects scalars", function()
  assert_eq(numlua.iterable({ 1, 2 }), true)
  assert_eq(numlua.iterable(numlua.zeros(2)), true)
  assert_eq(numlua.iterable("abc"), true)
  assert_eq(numlua.iterable(1), false)
  assert_eq(numlua.iterable(true), false)
  assert_eq(numlua.iterable(function() end), false)
end)

test("little_endian flag is exposed", function()
  assert_eq(numlua.little_endian, true)
end)

test("top-level matvec/vecmat aliases", function()
  local v = numlua.matvec({ { 1, 2 }, { 3, 4 } }, { 5, 6 })
  assert_tensor(v, { 17, 39 })
  local w = numlua.vecmat({ 1, 2 }, { { 3, 4 }, { 5, 6 } })
  assert_tensor(w, { 13, 16 })
end)
