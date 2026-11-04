#include <stdio.h>             

#define pi 3.14159  //global variable

float circleArea(float r); // function prototype



int main() {
    printf("Enter the radius of the circle: ");
    float radius = 0;
    scanf("%f", &radius);
     // function call - passing the value of radius as an argument to the circleArea function
    printf("Area = %.6f\n", circleArea(radius));
    return 0;
}


float circleArea(float r) {
    return pi * r * r; // function definition - returns the area of a circle given its radius
}