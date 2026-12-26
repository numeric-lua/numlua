--
-- flatiter attributes/methods, printoption linewidth/formatter fallbacks,
-- and ULP assertion helpers.
--

local numlua = require("numlua")

test("flatiter is a callable object with base/index/next/reset/copy", function()
  local t = numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "int64" })
  local it = numlua.flatiter(t)
  assert_true(it.base ~= nil)
  assert_eq(numlua.dtype(it.base), "int64")
  assert_eq(it.index, 0)
  assert_eq(it(), 1)
  assert_eq(it.index, 1)
  assert_eq(it:next(), 2)
  assert_eq(it.index, 2)
  local copy = it:copy()
  assert_eq(copy.index, 2)
  assert_eq(copy(), 3)
  assert_eq(it(), 3)
  assert_eq(it:reset(), it)
  assert_eq(it.index, 0)
  assert_eq(it(), 1)
  local empty = numlua.flatiter({})
  assert_eq(empty(), nil)
end)

test("printoptions and array2string accept linewidth alias", function()
  local wrapped = numlua.array2string(
    numlua.array({ 1, 2, 3 }, { dtype = "int64" }),
    { separator = ",", linewidth = 4 })
  assert_true(wrapped:find("\n", 1, true) ~= nil)
  local width = numlua.printoptions({ linewidth = 42 }, function()
    local options = numlua.get_printoptions()
    assert_eq(options.max_line_width, 42)
    assert_eq(options.linewidth, 42)
    return options.linewidth
  end)
  assert_eq(width, 42)
  assert_eq(numlua.get_printoptions().max_line_width, nil)
  assert_error(function()
    numlua.array2string(numlua.array({ 1 }), { linewidth = -1 })
  end, "non-negative")
  assert_error(function()
    numlua.array2string(numlua.array({ 1 }),
      { linewidth = 10, max_line_width = 20 })
  end, "disagree")
end)

test("formatter tables support all and category keys", function()
  local values = numlua.array({ 1.5, 2.5 }, { dtype = "float64" })
  local all_text = numlua.array2string(values, {
    formatter = { all = function(v) return "all:" .. tostring(v) end },
  })
  assert_true(all_text:find("all:1.5", 1, true) ~= nil)
  local float_text = numlua.array2string(values, {
    formatter = {
      float = function(v) return "float" end,
      int = function(v) return "int" end,
      all = function(v) return "all" end,
    },
  })
  assert_true(float_text:find("float", 1, true) ~= nil)
  local ints = numlua.array({ 1, 2 }, { dtype = "int64" })
  local int_text = numlua.array2string(ints, {
    formatter = { int = function(v) return "int:" .. tostring(v) end },
  })
  assert_true(int_text:find("int:1", 1, true) ~= nil)
  local bools = numlua.array({ true }, { dtype = "bool" })
  local bool_text = numlua.array2string(bools, {
    formatter = { bool = function(v) return tostring(v) end },
  })
  assert_true(bool_text:find("true", 1, true) ~= nil)
  local exact = numlua.array2string(values, {
    formatter = {
      float32 = function(v) return "f32" end,
      float64 = function(v) return "f64" end,
      float = function(v) return "float" end,
    },
  })
  assert_true(exact:find("f64", 1, true) ~= nil)
end)

test("assert_array_max_ulp reports and validates ULP differences", function()
  local a = numlua.array({ 1, 2 }, { dtype = "float64" })
  local b = numlua.array({ 1, numlua.nextafter(2, 3) },
    { dtype = "float64" })
  local diffs = numlua.testing.assert_array_max_ulp(a, b)
  assert_eq(diffs:dtype(), "float64")
  assert_near(diffs:totable(), { 0, 1 }, 0)
  assert_eq(numlua.testing.assert_array_max_ulp(a, b, 1):get(2), 1)
  assert_error(function()
    numlua.testing.assert_array_max_ulp(a, b, 0)
  end, "0 ULP")
  assert_error(function()
    numlua.testing.assert_array_max_ulp(a, { 1 }, 1)
  end, "shapes")
  assert_error(function()
    numlua.testing.assert_array_max_ulp(a, b, -1)
  end, "non-negative")
  local f32 = numlua.array({ 1, 2 }, { dtype = "float32" })
  local f32b = numlua.array({ 1, 2 + 2 ^ -22 }, { dtype = "float32" })
  assert_eq(numlua.testing.assert_array_max_ulp(f32, f32b, 1,
    "float32"):get(2), 1)
end)

test("assert_array_almost_equal_nulp compares relative spacing", function()
  local x = numlua.array({ 1, 2, 0 }, { dtype = "float64" })
  local y = numlua.array({ numlua.nextafter(1, 2),
    numlua.nextafter(2, 3), 0 }, { dtype = "float64" })
  assert_eq(numlua.testing.assert_array_almost_equal_nulp(x, y), true)
  assert_eq(numlua.testing.assert_array_almost_equal_nulp(x, x, 0), true)
  local far = numlua.array({ numlua.nextafter(numlua.nextafter(1, 2), 2),
    2, 0 }, { dtype = "float64" })
  assert_error(function()
    numlua.testing.assert_array_almost_equal_nulp(x, far, 1)
  end, "1 ULP")
  assert_eq(numlua.testing.assert_array_almost_equal_nulp(x, far, 2), true)
  assert_error(function()
    numlua.testing.assert_array_almost_equal_nulp(x, { 1 }, 1)
  end, "shapes")
  assert_error(function()
    numlua.testing.assert_array_almost_equal_nulp(x, y, -1)
  end, "non-negative")
end)
