--
-- Array-like inputs for var/std/ptp/argmax/argmin.
--

local numlua = require("numlua")

test("var accepts a table", function()
  assert_near(numlua.var({ 1, 2, 3 }):item(), 2 / 3, 1e-6)
end)

test("std accepts a table", function()
  assert_near(numlua.std({ 1, 2, 3 }):item(), math.sqrt(2 / 3), 1e-6)
end)

test("ptp accepts a table", function()
  assert_eq(numlua.ptp({ 4, 1, 9 }):item(), 8)
end)

test("argmax accepts a table", function()
  assert_eq(numlua.argmax({ 1, 5, 3 }):item(), 2)
end)

test("argmin accepts a table", function()
  assert_eq(numlua.argmin({ 4, 1, 3 }):item(), 2)
end)
