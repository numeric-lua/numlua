--
-- Array-like inputs for copy/shape helpers.
--

local numlua = require("numlua")

test("copy accepts a table", function()
  assert_tensor(numlua.copy({ 1, 2 }), { 1, 2 })
end)

test("ascontiguousarray accepts a table", function()
  assert_tensor(numlua.ascontiguousarray({ { 1, 2 } }), { { 1, 2 } })
end)

test("shape accepts a table", function()
  local sizes = numlua.shape({ { 1, 2 }, { 3, 4 } })
  assert_eq(sizes[1], 2)
  assert_eq(sizes[2], 2)
end)

test("unsqueeze accepts a table", function()
  assert_shape(numlua.unsqueeze({ 1, 2 }, 1), { 1, 2 })
end)

test("matrix_transpose accepts a table", function()
  assert_tensor(numlua.matrix_transpose({ { 1, 2 }, { 3, 4 } }),
    { { 1, 3 }, { 2, 4 } })
end)
