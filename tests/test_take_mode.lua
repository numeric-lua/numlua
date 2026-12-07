--
-- take modes.
--

local numlua = require("numlua")

local values = numlua.array({ 10, 20, 30 }, { dtype = "int64" })

test("take wrap wraps flat indices", function()
  assert_tensor(numlua.take(values, numlua.array({ 5, 7 }, { dtype = "int64" }), nil, "wrap"), { 20, 10 })
end)

test("take clip clips flat indices", function()
  assert_tensor(numlua.take(values, numlua.array({ -5, 9 }, { dtype = "int64" }), nil, "clip"), { 10, 30 })
end)

test("take wrap works along an axis", function()
  local matrix = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  assert_tensor(numlua.take(matrix, numlua.array({ 4, 5 }, { dtype = "int64" }), 2, "wrap"),
    { { 1, 2 }, { 4, 5 } })
end)

test("take clip works along an axis", function()
  local matrix = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  assert_tensor(numlua.take(matrix, numlua.array({ -5, 9 }, { dtype = "int64" }), 2, "clip"),
    { { 1, 3 }, { 4, 6 } })
end)

test("take validates mode and zero indices", function()
  assert_error(function() numlua.take(values, numlua.array({ 1 }, { dtype = "int64" }), nil, "bad") end,
    "mode")
  assert_error(function() numlua.take(values, numlua.array({ 0 }, { dtype = "int64" }), nil, "wrap") end,
    "index 0")
  assert_tensor(numlua.take(values, numlua.array({ 1 }, { dtype = "int64" }), nil, "raise"), { 10 })
end)
