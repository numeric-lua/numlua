--
-- pow/True_/False_ aliases and NumPy error-state compatibility helpers.
--

local numlua = require("numlua")

test("pow and boolean aliases", function()
  assert_tensor(numlua.pow({ 2, 3 }, 2), { 4, 9 })
  assert_eq(numlua.True_, true)
  assert_eq(numlua.False_, false)
end)

test("seterr/geterr manage error state table", function()
  local original = numlua.geterr()
  assert_eq(original.divide, "warn")
  local previous = numlua.seterr({ divide = "raise", invalid = "ignore" })
  assert_eq(previous.divide, "warn")
  local current = numlua.geterr()
  assert_eq(current.divide, "raise")
  assert_eq(current.invalid, "ignore")
  assert_eq(current.over, "warn")
  assert_error(function() numlua.seterr({ bad = "raise" }) end, "unknown option")
  assert_error(function() numlua.seterr({ divide = "nope" }) end,
    "invalid mode")
  numlua.seterr(original)
end)

test("seterrcall/geterrcall store callback", function()
  local handler = function() end
  local old = numlua.seterrcall(handler)
  assert_eq(numlua.geterrcall(), handler)
  local previous = numlua.seterrcall(nil)
  assert_eq(previous, handler)
  assert_eq(numlua.geterrcall(), nil)
  numlua.seterrcall(old)
  assert_error(function() numlua.seterrcall(1) end, "function or nil")
end)

test("getbufsize/setbufsize manage buffer size", function()
  local original = numlua.getbufsize()
  assert_eq(original, 8192)
  numlua.setbufsize(4096)
  assert_eq(numlua.getbufsize(), 4096)
  assert_error(function() numlua.setbufsize(-1) end, "non-negative")
  assert_error(function() numlua.setbufsize(1.5) end, "non-negative")
  numlua.setbufsize(original)
end)
