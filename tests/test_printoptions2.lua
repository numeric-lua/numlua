--
-- Expanded array2string/print options.
--

local numlua = require("numlua")

test("array2string summarizes with threshold/edgeitems", function()
  local values = numlua.arange(1, 11)
  assert_eq(numlua.array2string(values, { threshold = 5, edgeitems = 2 }),
    "[1 2 ... 9 10]")
  assert_eq(numlua.array2string(values, { threshold = 20, edgeitems = 2 }),
    "[1 2 3 4 5 6 7 8 9 10]")
end)

test("array2string wraps flat output at max_line_width", function()
  local text = numlua.array2string(numlua.array({ 1, 2, 3 }),
    { max_line_width = 3 })
  assert_eq(text, "[1 2\n3]")
end)

test("array2string supports a sign option", function()
  assert_eq(numlua.array2string(numlua.array({ 1, -2 }),
    { sign = "+" }), "[+1 -2]")
  assert_eq(numlua.array2string(numlua.array({ 1, 2 }),
    { sign = " " }), "[ 1  2]")
  assert_error(function() numlua.array2string(numlua.array({ 1 }),
    { sign = "x" }) end, "sign")
end)

test("set_printoptions manages the new keys", function()
  numlua.set_printoptions({ threshold = 5, edgeitems = 1,
    max_line_width = 20, sign = "+" })
  local options = numlua.get_printoptions()
  assert_eq(options.threshold, 5)
  assert_eq(options.edgeitems, 1)
  assert_eq(options.max_line_width, 20)
  assert_eq(options.sign, "+")
  assert_eq(numlua.array2string(numlua.arange(1, 11)),
    "[+1 ... +10]")
  numlua.set_printoptions(nil)
  assert_eq(numlua.get_printoptions().threshold, 0)
  assert_error(function() numlua.set_printoptions({ threshold = -1 }) end,
    "threshold")
end)

test("printoptions scopes and restores settings", function()
  local old_precision = numlua.get_printoptions().precision
  local text = numlua.printoptions({ precision = 2 }, function()
    return numlua.array2string(numlua.array({ 1.234 }))
  end)
  assert_eq(text, "[1.2]")
  assert_eq(numlua.get_printoptions().precision, old_precision)
  local restore = numlua.printoptions({ precision = 1 })
  assert_eq(numlua.get_printoptions().precision, 1)
  restore()
  assert_eq(numlua.get_printoptions().precision, old_precision)
  assert_error(function()
    numlua.printoptions({ precision = 1 }, function() error("boom") end)
  end, "boom")
  assert_eq(numlua.get_printoptions().precision, old_precision)
end)
