--
-- Global print options.
--

local numlua = require("numlua")

test("set_printoptions changes array2string defaults", function()
  numlua.set_printoptions({ precision = 2, separator = ", ",
    prefix = "<", suffix = ">" })
  local options = numlua.get_printoptions()
  assert_eq(options.precision, 2)
  assert_eq(options.separator, ", ")
  assert_eq(numlua.array2string(numlua.array({ 1.234, 5.678 },
    { dtype = "float64" })), "<[1.2, 5.7]>")
  numlua.set_printoptions(nil)
  assert_eq(numlua.get_printoptions().precision, 8)
end)

test("set_printoptions validates options", function()
  assert_error(function() numlua.set_printoptions({ nope = true }) end,
    "unknown option")
  assert_error(function() numlua.set_printoptions({ precision = -1 }) end,
    "precision")
end)
