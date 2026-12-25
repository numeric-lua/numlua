--
-- N-D trim_zeros parity (axis, trim modes, empty input).
--

local numlua = require("numlua")

test("trim_zeros bounding box for N-D without axis", function()
  local t = numlua.array({
    { 0, 0, 0, 0 },
    { 0, 1, 2, 0 },
    { 0, 3, 4, 0 },
    { 0, 0, 0, 0 },
  })
  assert_tensor(numlua.trim_zeros(t), { { 1, 2 }, { 3, 4 } })
  local cube = numlua.zeros(3, 3, 3)
  cube:set(2, 2, 2, 5)
  local trimmed = numlua.trim_zeros(cube)
  assert_near(trimmed:sizes(), { 1, 1, 1 })
  assert_eq(trimmed:get(1, 1, 1), 5)
end)

test("trim_zeros single axis trims only that dimension", function()
  local t = numlua.array({
    { 0, 0, 0, 0 },
    { 0, 1, 2, 0 },
    { 0, 3, 4, 0 },
    { 0, 0, 0, 0 },
  })
  assert_near(numlua.trim_zeros(t, "fb", 1):sizes(), { 2, 4 })
  assert_near(numlua.trim_zeros(t, "fb", 2):sizes(), { 4, 2 })
  assert_near(numlua.trim_zeros(t, "fb", -1):sizes(), { 4, 2 })
  assert_tensor(numlua.trim_zeros(t, "fb", 1),
    { { 0, 1, 2, 0 }, { 0, 3, 4, 0 } })
end)

test("trim_zeros axis tables and empty axis table", function()
  local t = numlua.array({
    { 0, 0, 0, 0 },
    { 0, 1, 2, 0 },
    { 0, 3, 4, 0 },
    { 0, 0, 0, 0 },
  })
  assert_tensor(numlua.trim_zeros(t, "fb", { 1, 2 }),
    { { 1, 2 }, { 3, 4 } })
  assert_near(numlua.trim_zeros(t, "fb", {}):sizes(), { 4, 4 })
  assert_error(function() numlua.trim_zeros(t, "fb", { 1, 1 }) end,
    "repeated axis")
  assert_error(function() numlua.trim_zeros(t, "fb", 0) end,
    "non-zero integer")
end)

test("trim_zeros supports f/b modes on N-D axes", function()
  local t = numlua.array({
    { 0, 0 },
    { 1, 2 },
    { 3, 4 },
    { 0, 0 },
  })
  assert_near(numlua.trim_zeros(t, "f", 1):sizes(), { 3, 2 })
  assert_near(numlua.trim_zeros(t, "b", 1):sizes(), { 3, 2 })
  assert_tensor(numlua.trim_zeros(t, "f", 1),
    { { 1, 2 }, { 3, 4 }, { 0, 0 } })
  assert_tensor(numlua.trim_zeros(t, "b", 1),
    { { 0, 0 }, { 1, 2 }, { 3, 4 } })
end)

test("trim_zeros handles all-zero N-D, bool, NaN, and 0-D", function()
  local z = numlua.trim_zeros(numlua.zeros(2, 3))
  assert_near(z:sizes(), { 0, 0 })
  local za = numlua.trim_zeros(numlua.zeros(2, 3), "fb", 2)
  assert_near(za:sizes(), { 2, 0 })
  local b = numlua.array({ { false, false }, { false, true } })
  assert_tensor(numlua.trim_zeros(b), { { true } })
  local nanm = numlua.array({ { 0, 0 }, { 0 / 0, 0 } })
  assert_near(numlua.trim_zeros(nanm):sizes(), { 1, 1 })
  local scalar = numlua.trim_zeros(5)
  assert_shape(scalar, {})
  assert_eq(scalar:item(), 5)
  assert_error(function() numlua.trim_zeros(1, "fb", 1) end, "out of bounds")
  local zero_d = numlua.trim_zeros(0)
  assert_shape(zero_d, {})
end)
