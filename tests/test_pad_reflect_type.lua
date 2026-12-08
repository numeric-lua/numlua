--
-- pad reflect_type=odd.
--

local numlua = require("numlua")

local values = numlua.array({ 1, 2, 3 }, { dtype = "int64" })

test("reflect odd reflects around the edge value", function()
  assert_tensor(numlua.pad(values, 2, "reflect", nil, "odd"),
    { -1, 0, 1, 2, 3, 4, 5 })
end)

test("symmetric odd repeats the edge with sign change", function()
  assert_tensor(numlua.pad(values, 2, "symmetric", nil, "odd"),
    { 0, 1, 1, 2, 3, 3, 4 })
end)

test("reflect odd supports N-D tensors", function()
  local matrix = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" })
  local padded = numlua.pad(matrix, 1, "reflect", nil, "odd")
  assert_shape(padded, { 4, 4 })
  assert_eq(padded:get(1, 2), -1)
  assert_eq(padded:get(2, 1), 0)
end)

test("reflect even remains the default", function()
  assert_tensor(numlua.pad(values, 2, "reflect"),
    { 3, 2, 1, 2, 3, 2, 1 })
end)

test("pad validates reflect_type", function()
  assert_error(function()
    numlua.pad(values, 1, "reflect", nil, "bad")
  end, "reflect_type")
  assert_error(function()
    numlua.pad(values, 1, "edge", nil, "odd")
  end, "only valid")
end)
