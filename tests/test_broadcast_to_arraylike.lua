--
-- Array-like inputs for broadcast_to.
--

local numlua = require("numlua")

test("broadcast_to accepts a table", function()
  assert_tensor(numlua.broadcast_to({ 1, 2 }, { 3, 2 }),
    { { 1, 2 }, { 1, 2 }, { 1, 2 } })
end)

test("broadcast_to accepts a number", function()
  assert_tensor(numlua.broadcast_to(7, { 2, 2 }),
    { { 7, 7 }, { 7, 7 } })
end)

test("broadcast_to accepts a boolean", function()
  assert_tensor(numlua.broadcast_to(true, { 2 }), { true, true })
end)

test("broadcast_to preserves shape validation", function()
  assert_error(function()
    numlua.broadcast_to({ 1, 2, 3 }, { 2, 2 })
  end, "expanded")
end)

test("broadcast_to rejects non-numeric inputs", function()
  assert_error(function() numlua.broadcast_to("x", { 2 }) end,
    "tensor, table, or number")
  assert_error(function() numlua.broadcast_to({ "x" }, { 2 }) end,
    "not numeric")
end)
