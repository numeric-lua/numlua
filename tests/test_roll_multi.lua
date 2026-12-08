--
-- Multi-axis roll.
--

local numlua = require("numlua")

local values = numlua.array({
  { 1, 2, 3 }, { 4, 5, 6 },
}, { dtype = "int64" })

test("roll accepts shift and axis tables", function()
  assert_tensor(numlua.roll(values, { 1, 1 }, { 1, 2 }),
    { { 6, 4, 5 }, { 3, 1, 2 } })
end)

test("roll broadcasts a scalar shift over axis tables", function()
  assert_tensor(numlua.roll(values, 1, { 1, 2 }),
    { { 6, 4, 5 }, { 3, 1, 2 } })
end)

test("roll supports negative axes", function()
  assert_tensor(numlua.roll(values, { 1, 1 }, { -2, -1 }),
    { { 6, 4, 5 }, { 3, 1, 2 } })
end)

test("roll sums table shifts without an axis", function()
  assert_tensor(numlua.roll(numlua.array({ 1, 2, 3, 4 },
    { dtype = "int64" }), { 1, 2 }), { 2, 3, 4, 1 })
end)

test("roll validates table lengths and shifts", function()
  assert_error(function() numlua.roll(values, { 1 }, { 1, 2 }) end,
    "lengths")
  assert_error(function() numlua.roll(values, { 1.5 }, 1) end,
    "integers")
end)
