#include <stdio.h>

int main() {
    char name[50];
    int id=0;
    float literature=0, math=0, english=0, total=0, average=0;

    printf("Enter the Name of the Student: ");
    scanf("%s", name);

    printf("Enter the No of the student: ");
    scanf("%d", &id);

    printf("Enter the marks of Literature, Math and English: ");
    scanf("%f %f %f", &literature, &math, &english);

    total = literature + math + english;
    average = total / 3;

    printf("\nName of Student: %s\n", name);
    printf("ID: %d\n", id);
    printf("Marks in Literature: %.2f\n", literature);
    printf("Marks in Math: %.2f\n", math);
    printf("Marks in English: %.2f\n", english);
    printf("Total Marks = %.2f\n", total);
    printf("Average = %.2f\n", average);

    if (average >= 60) {
        printf("Division: A\n");
    } else if (average >= 48) {
        printf("Division: B\n");
    } else if (average >= 36) {
        printf("Division: Pass\n");
    } else {
        printf("Division: Fail\n");
    }

    return 0;
}
