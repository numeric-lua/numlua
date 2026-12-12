--
-- Array-like inputs for binary ufuncs.
--

local numlua = require("numlua")

test("add accepts tables", function()
  assert_tensor(numlua.add({ 1, 2 }, { 3, 4 }), { 4, 6 })
end)

test("subtract accepts a left table", function()
  assert_tensor(numlua.subtract({ 5, 7 }, 2), { 3, 5 })
end)

test("multiply accepts a right table", function()
  assert_tensor(numlua.multiply(3, { 2, 4 }), { 6, 12 })
end)

test("divide accepts tables", function()
  assert_near(numlua.divide({ 4, 9 }, { 2, 3 }):totable(), { 2, 3 }, 1e-6)
end)

test("power accepts tables", function()
  assert_tensor(numlua.power({ 2, 3 }, { 2, 2 }), { 4, 9 })
end)
