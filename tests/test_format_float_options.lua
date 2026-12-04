--
-- unique and padding options for standalone float formatters.
--

local numlua = require("numlua")

test("format_float_positional unique round-trips", function()
  local value = 1 / 3
  local text = numlua.format_float_positional(value, { unique = true })
  assert_eq(tonumber(text), value)
  assert_true(#text <= 18)
end)

test("format_float_scientific unique round-trips", function()
  local value = 1 / 3
  local text = numlua.format_float_scientific(value, { unique = true })
  assert_eq(tonumber(text), value)
  assert_true(text:find("e") ~= nil)
end)

test("format_float_positional pads both sides", function()
  local text = numlua.format_float_positional(1.5, {
    precision = 1, pad_left = 3, pad_right = 2,
  })
  assert_eq(text, "   1.5  ")
end)

test("format_float_scientific pads both sides", function()
  local text = numlua.format_float_scientific(1.5, {
    precision = 1, pad_left = 1, pad_right = 1,
  })
  assert_eq(text, " 1.5e+00 ")
end)

test("float formatter options validate", function()
  assert_error(function() numlua.format_float_positional(1, {
    pad_left = -1,
  }) end, "pad_left")
  assert_error(function() numlua.format_float_positional(1, {
    unique = 1,
  }) end, "unique")
  assert_error(function() numlua.format_float_positional(1, {
    nope = true,
  }) end, "unknown")
end)
