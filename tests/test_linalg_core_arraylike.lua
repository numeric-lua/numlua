--
-- Array-like inputs for norm/det/inv/solve/matrix_power.
--

local numlua = require("numlua")

test("norm accepts a table", function()
  assert_near(numlua.linalg.norm({ 3, 4 }):item(), 5, 1e-6)
end)

test("det accepts a table", function()
  assert_near(numlua.linalg.det({ { 1, 2 }, { 3, 4 } }):item(), -2, 1e-6)
end)

test("inv accepts a table", function()
  assert_tensor(numlua.linalg.inv({ { 1, 0 }, { 0, 2 } }),
    { { 1, 0 }, { 0, 0.5 } })
end)

test("solve accepts tables", function()
  assert_tensor(numlua.linalg.solve({ { 2, 0 }, { 0, 4 } }, { 6, 8 }),
    { 3, 2 })
end)

test("matrix_power accepts a table", function()
  assert_tensor(numlua.linalg.matrix_power({ { 1, 1 }, { 0, 1 } }, 2),
    { { 1, 2 }, { 0, 1 } })
end)
