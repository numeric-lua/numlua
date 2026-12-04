--
-- nan/inf strings and float modes.
--

local numlua = require("numlua")

test("array2string customizes NaN and infinity strings", function()
  local text = numlua.array2string(numlua.array({ 0 / 0, math.huge,
    -math.huge }, { dtype = "float64" }), {
    nanstr = "NaN", infstr = "Inf",
  })
  assert_eq(text, "[NaN Inf -Inf]")
end)

test("floatmode fixed uses decimal places", function()
  assert_eq(numlua.array2string(numlua.array({ 1.2345 },
    { dtype = "float64" }), { floatmode = "fixed", precision = 2 }), "[1.23]")
end)

test("floatmode unique round-trips values", function()
  local value = 1 / 3
  local text = numlua.array2string(numlua.array({ value },
    { dtype = "float64" }), { floatmode = "unique" })
  assert_eq(tonumber(text:sub(2, -2)), value)
end)

test("set_printoptions stores special strings", function()
  numlua.set_printoptions({ nanstr = "N/A", infstr = "INF" })
  assert_eq(numlua.array2string(numlua.array({ 0 / 0, math.huge })),
    "[N/A INF]")
  numlua.set_printoptions(nil)
end)

test("set_printoptions validates floatmode", function()
  numlua.set_printoptions({ floatmode = "fixed", precision = 1 })
  -- 1.25 is an exact binary tie: LuaJIT 2.1 release builds format it as
  -- "1.3" while newer builds round half-even to "1.2".  Use a non-tie value
  -- so this checks floatmode/precision, not the LuaJIT build's printf.
  assert_eq(numlua.array2string(numlua.array({ 1.24 })), "[1.2]")
  numlua.set_printoptions(nil)
  assert_error(function() numlua.set_printoptions({ floatmode = "bad" }) end,
    "floatmode")
  assert_error(function() numlua.array2string(numlua.array({ 1 }),
    { nanstr = 1 }) end, "nanstr")
end)
