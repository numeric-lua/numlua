--
-- NumPy 2.x array/linalg aliases.
--

local numlua = require("numlua")

test("permuted accepts a table", function()
  assert_tensor(numlua.permuted({ { 1, 2, 3 }, { 4, 5, 6 } }, { 2, 1 }),
    { { 1, 4 }, { 2, 5 }, { 3, 6 } })
end)

test("linalg.vecdot accepts tables", function()
  assert_near(numlua.linalg.vecdot({ 1, 2 }, { 3, 4 }):item(), 11, 1e-6)
end)

test("linalg.trace accepts a table", function()
  assert_eq(numlua.linalg.trace({ { 1, 2 }, { 3, 4 } }):item(), 5)
end)

test("linalg.diagonal accepts a table", function()
  assert_tensor(numlua.linalg.diagonal({ { 1, 2 }, { 3, 4 } }), { 1, 4 })
end)

test("linalg.matrix_transpose accepts a table", function()
  assert_tensor(numlua.linalg.matrix_transpose(
    { { 1, 2 }, { 3, 4 } }), { { 1, 3 }, { 2, 4 } })
end)
