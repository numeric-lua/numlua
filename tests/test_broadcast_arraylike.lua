--
-- Array-like inputs for broadcast helpers.
--

local numlua = require("numlua")

test("broadcast_arrays accepts tables", function()
  local a, b = numlua.broadcast_arrays({ 1, 2 }, { { 3 }, { 4 } })
  assert_shape(a, { 2, 2 })
  assert_shape(b, { 2, 2 })
end)

test("broadcast_arrays accepts scalar numbers", function()
  local a, b = numlua.broadcast_arrays({ 1, 2 }, 7)
  assert_tensor(a, { 1, 2 })
  assert_tensor(b, { 7, 7 })
end)

test("broadcast_arrays mixes tensors and tables", function()
  local a, b = numlua.broadcast_arrays(numlua.array({ 1, 2 }), { { 3 }, { 4 } })
  assert_shape(a, { 2, 2 })
  assert_shape(b, { 2, 2 })
end)

test("broadcast metadata accepts tables", function()
  local info = numlua.broadcast({ 1, 2 }, { { 3 }, { 4 } })
  assert_eq(table.concat(info.shape, "x"), "2x2")
  assert_eq(info.numiter, 4)
end)

test("broadcast helpers validate array-like inputs", function()
  assert_error(function() numlua.broadcast_arrays("x") end, "must be")
  assert_error(function() numlua.broadcast({}, "x") end, "must be")
end)
