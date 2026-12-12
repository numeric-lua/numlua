--
-- Array-like inputs for unary ufuncs.
--

local numlua = require("numlua")

test("sqrt accepts a table", function()
  assert_near(numlua.sqrt({ 1, 4, 9 }):totable(), { 1, 2, 3 }, 1e-6)
end)

test("exp accepts a table", function()
  assert_near(numlua.exp({ 0, 1 }):totable(), { 1, math.exp(1) }, 1e-6)
end)

test("log accepts a table", function()
  assert_near(numlua.log({ 1, math.exp(1) }):totable(), { 0, 1 }, 1e-6)
end)

test("abs accepts a table", function()
  assert_tensor(numlua.abs({ -1, 2, -3 }), { 1, 2, 3 })
end)

test("sin accepts a table", function()
  assert_near(numlua.sin({ 0, math.pi / 2 }):totable(), { 0, 1 }, 1e-6)
end)
