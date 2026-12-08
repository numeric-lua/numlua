--
-- Per-axis pad modes.
--

local numlua = require("numlua")

local values = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
  { dtype = "int64" })

test("pad accepts a table of modes", function()
  local padded = numlua.pad(values, { { 1, 0 }, { 0, 1 } },
    { "edge", "constant" }, 9)
  assert_tensor(padded, {
    { 1, 2, 3, 9 }, { 1, 2, 3, 9 }, { 4, 5, 6, 9 },
  })
end)

test("pad combines reflect and wrap modes", function()
  local padded = numlua.pad(values, 1, { "reflect", "wrap" })
  assert_shape(padded, { 4, 5 })
  assert_eq(padded:get(1, 1), 6)
  assert_eq(padded:get(2, 1), 3)
end)

test("pad mode tables use per-axis values", function()
  local padded = numlua.pad(values, { { 1, 0 }, { 0, 1 } },
    { "constant", "constant" }, { { 9, 0 }, { 0, 8 } })
  assert_eq(padded:get(1, 1), 9)
  assert_eq(padded:get(2, 4), 8)
end)

test("pad validates mode table length", function()
  assert_error(function()
    numlua.pad(values, 1, { "edge" })
  end, "one entry")
end)

test("pad validates mode table entries", function()
  assert_error(function()
    numlua.pad(values, 1, { "edge", "bad" })
  end, "invalid mode")
end)
