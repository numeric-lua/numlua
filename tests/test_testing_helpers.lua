--
-- numlua.testing assertion helpers.
--

local numlua = require("numlua")
local testing = numlua.testing

test("testing.assert_equal compares values", function()
  assert_eq(testing.assert_equal({ 1, 2, 3 }, numlua.array({ 1, 2, 3 })),
    true)
  assert_error(function()
    testing.assert_equal({ 1, 2 }, { 1, 3 }, { err_msg = "custom" })
  end, "custom")
  assert_error(function()
    testing.assert_equal({ 1 }, { 1 }, { bad = true })
  end, "unknown option")
end)

test("testing.assert_array_equal checks shape, NaN, and strict dtypes", function()
  local nan = { 0 / 0, 1 }
  assert_eq(testing.assert_array_equal(nan, nan), true)
  assert_error(function()
    testing.assert_array_equal({ 1, 2 }, { 1, 2, 3 })
  end, "shapes are not equal")
  assert_error(function()
    testing.assert_array_equal(
      numlua.array({ 1, 2 }, { dtype = "int64" }),
      numlua.array({ 1, 2 }, { dtype = "float64" }),
      { strict = true })
  end, "dtypes")
end)

test("testing.assert_allclose checks tolerances", function()
  assert_eq(testing.assert_allclose({ 1.0, 2.0 }, { 1.0 + 1e-10, 2.0 }), true)
  assert_eq(testing.assert_allclose({ 0 / 0 }, { 0 / 0 }), true)
  assert_error(function()
    testing.assert_allclose({ 1 }, { 2 }, { atol = 0.1 })
  end, "not close")
  assert_error(function()
    testing.assert_allclose({ 0 / 0 }, { 0 / 0 }, { equal_nan = false })
  end, "not close")
  assert_error(function()
    testing.assert_allclose({ 1 }, { 1 }, { rtol = -1 })
  end, "non-negative")
end)

test("testing.assert_array_almost_equal uses decimal tolerance", function()
  assert_eq(testing.assert_array_almost_equal({ 1.0000001 }, { 1.0 }, 6), true)
  assert_error(function()
    testing.assert_array_almost_equal({ 1.1 }, { 1.0 }, 6)
  end, "almost equal")
  assert_error(function()
    testing.assert_array_almost_equal({ 1, 2 }, { 1, 2, 3 })
  end, "shapes")
end)

test("testing.assert_raises returns errors and forwards args", function()
  local message = testing.assert_raises(function(a, b)
    error("boom " .. tostring(a + b))
  end, 2, 3)
  assert_true(message:find("boom 5", 1, true) ~= nil)
  assert_error(function()
    testing.assert_raises(function() return 1 end)
  end, "did not raise")
  assert_error(function() testing.assert_raises(1) end, "function")
end)
