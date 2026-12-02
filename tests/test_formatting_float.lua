--
-- format_float_positional/scientific and array2string formatters.
--

local numlua = require("numlua")

test("format_float_positional supports precision/trim/sign", function()
  assert_eq(numlua.format_float_positional(1.23, { precision = 3 }),
    "1.230")
  assert_eq(numlua.format_float_positional(1.23,
    { precision = 3, trim = "-" }), "1.23")
  assert_eq(numlua.format_float_positional(1.23,
    { precision = 2, sign = true }), "+1.23")
  assert_error(function() numlua.format_float_positional("1") end, "number")
end)

test("format_float_scientific trims mantissa zeros", function()
  assert_eq(numlua.format_float_scientific(1.2, { precision = 2 }),
    "1.20e+00")
  assert_eq(numlua.format_float_scientific(1.2,
    { precision = 2, trim = "0" }), "1.2e+00")
  assert_eq(numlua.format_float_scientific(-1.2,
    { precision = 1, trim = "-" }), "-1.2e+00")
end)

test("array2string accepts a formatter function", function()
  local text = numlua.array2string(numlua.array({ 1.234, 5.678 },
    { dtype = "float64" }), {
    formatter = function(value) return string.format("%.1f", value) end,
  })
  assert_eq(text, "[1.2 5.7]")
end)

test("array2string accepts a dtype formatter table", function()
  local text = numlua.array2string(numlua.array({ 1, 2 },
    { dtype = "float64" }), {
    formatter = {
      float64 = function(value) return "x" .. tostring(value) end,
    },
  })
  assert_eq(text, "[x1 x2]")
  assert_error(function()
    numlua.array2string(numlua.array({ 1 }), { formatter = { bad = 1 } })
  end, "formatter")
end)

test("set_printoptions stores a global formatter", function()
  numlua.set_printoptions({ formatter = function(value)
    return "<" .. tostring(value) .. ">"
  end })
  assert_eq(numlua.array2string(numlua.array({ 1, 2 })), "[<1> <2>]")
  numlua.set_printoptions(nil)
  assert_eq(numlua.array2string(numlua.array({ 1, 2 })), "[1 2]")
  assert_error(function() numlua.set_printoptions({ formatter = 1 }) end,
    "formatter")
end)
